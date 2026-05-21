"""Orchestration for long-form reading synthesis.

The pipeline chunks a document, freezes one voice, synthesizes every chunk with
that voice, transcribes each segment with ASR, and rewrites only the kanji that
the transcript shows were misread (to their hiragana reading) before
regenerating just the affected segments. It then emits per-segment audio plus a
concatenated long-form file with a timestamped manifest.

The ground-truth label (``Chunk.text``) keeps its kanji; only ``synthesis_text``
(what the TTS model reads) is rewritten, so the dataset transcript stays correct.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

try:
    import numpy as np
    import soundfile as sf
except ImportError:
    np = None
    sf = None

from persona_audio_generator.chunking import (
    chunk_document,
    opening_text,
    strip_leading_gloss,
)
from persona_audio_generator.models import Segment
from persona_audio_generator.pronunciation import (
    detect_pronunciation_issues,
    rewrite_with_detected_issues,
)
from persona_audio_generator.quality import character_error_rate, kanji_error_rate

if TYPE_CHECKING:
    from pathlib import Path

    from persona_audio_generator.asr import Transcriber
    from persona_audio_generator.config import PipelineConfig
    from persona_audio_generator.models import Chunk, Document, VoiceSpec
    from persona_audio_generator.tts import AudioArtifact, ReadingSynthesizer


@dataclass(frozen=True, slots=True)
class ReadingRun:
    run_dir: Path
    document: Document
    voice: VoiceSpec
    chunks: tuple[Chunk, ...]
    segments: tuple[Segment, ...]
    concat_path: Path | None
    manifest_path: Path
    mean_character_error_rate: float
    mean_kanji_error_rate: float
    passed: bool


class ReadingPipeline:
    def __init__(
        self,
        config: PipelineConfig,
        synthesizer: ReadingSynthesizer,
        transcriber: Transcriber,
    ) -> None:
        self.config = config
        self.synthesizer = synthesizer
        self.transcriber = transcriber

    def run(
        self,
        document: Document,
        voice: VoiceSpec,
        output_dir: Path,
    ) -> ReadingRun:
        output_dir.mkdir(parents=True, exist_ok=True)
        if self.config.chunking.strip_leading_gloss:
            document = dataclasses.replace(
                document,
                text=strip_leading_gloss(document.text),
            )
        ordered = chunk_document(document, self.config.chunking)
        if not ordered:
            msg = f"document {document.doc_id} produced no chunks"
            raise ValueError(msg)
        voice = self._ensure_seed(voice, document)
        voice = self._verify_reference(voice)

        _write_json(output_dir / "document.json", document.to_dict())
        _write_json(output_dir / "voice.json", voice.to_dict())

        segments_dir = output_dir / "segments"
        chunks_by_id = {chunk.chunk_id: chunk for chunk in ordered}
        artifacts_by_id, transcripts = self._synthesize_and_transcribe(
            voice,
            tuple(ordered),
            segments_dir,
        )
        self._correct(voice, chunks_by_id, artifacts_by_id, transcripts, segments_dir)

        final_chunks = tuple(chunks_by_id[chunk.chunk_id] for chunk in ordered)
        final_artifacts = tuple(artifacts_by_id[chunk.chunk_id] for chunk in ordered)
        quality_rows = self._quality_rows(final_chunks, transcripts)
        concat_path, timeline = self._concatenate(final_artifacts, output_dir)
        segments = _build_segments(final_artifacts, timeline)

        mean_cer = _mean_metric(quality_rows, "character_error_rate")
        mean_ker = _mean_metric(quality_rows, "kanji_error_rate")
        passed = all(row["passed"] for row in quality_rows)
        self._write_outputs(
            output_dir,
            document,
            voice,
            final_chunks,
            segments,
            transcripts,
            quality_rows,
            concat_path,
            mean_cer,
            mean_ker,
            passed=passed,
        )
        return ReadingRun(
            run_dir=output_dir,
            document=document,
            voice=voice,
            chunks=final_chunks,
            segments=segments,
            concat_path=concat_path,
            manifest_path=output_dir / "manifest.json",
            mean_character_error_rate=mean_cer,
            mean_kanji_error_rate=mean_ker,
            passed=passed,
        )

    def _synthesize_and_transcribe(
        self,
        voice: VoiceSpec,
        chunks: tuple[Chunk, ...],
        segments_dir: Path,
    ) -> tuple[dict[str, AudioArtifact], dict[str, str]]:
        artifacts = self.synthesizer.synthesize(voice, chunks, segments_dir)
        transcriptions = self.transcriber.transcribe_artifacts(artifacts)
        return (
            {artifact.chunk_id: artifact for artifact in artifacts},
            {item.chunk_id: item.text for item in transcriptions},
        )

    def _correct(
        self,
        voice: VoiceSpec,
        chunks_by_id: dict[str, Chunk],
        artifacts_by_id: dict[str, AudioArtifact],
        transcripts: dict[str, str],
        segments_dir: Path,
    ) -> None:
        for _ in range(self.config.quality.max_regeneration_attempts):
            rewritten = self._rewrite_failed(chunks_by_id, transcripts)
            if not rewritten:
                break
            chunks_by_id.update(rewritten)
            targets = tuple(rewritten.values())
            new_artifacts = self.synthesizer.synthesize(voice, targets, segments_dir)
            for artifact in new_artifacts:
                artifacts_by_id[artifact.chunk_id] = artifact
            for item in self.transcriber.transcribe_artifacts(new_artifacts):
                transcripts[item.chunk_id] = item.text

    def _rewrite_failed(
        self,
        chunks_by_id: dict[str, Chunk],
        transcripts: dict[str, str],
    ) -> dict[str, Chunk]:
        rewritten: dict[str, Chunk] = {}
        for chunk_id, chunk in chunks_by_id.items():
            transcript = transcripts.get(chunk_id, "")
            # Judge against the original kanji: a chunk needs work only if the
            # ASR failed to reproduce the expected kanji.
            if kanji_error_rate(chunk.text, transcript) <= self._kanji_threshold:
                continue
            issues = detect_pronunciation_issues(
                expected=chunk.text,
                transcript=transcript,
                overrides=self.config.pronunciation_overrides,
            )
            corrected = rewrite_with_detected_issues(chunk.text, issues)
            if corrected != chunk.text_for_synthesis:
                rewritten[chunk_id] = chunk.with_synthesis_text(corrected)
        return rewritten

    def _verify_reference(self, voice: VoiceSpec) -> VoiceSpec:
        reference_path = self.synthesizer.prepare_reference(voice)
        if reference_path is None:
            return voice
        transcript = self.transcriber.transcribe_path(reference_path)
        if (
            not transcript
            or kanji_error_rate(voice.seed_text, transcript) <= self._kanji_threshold
        ):
            return voice
        issues = detect_pronunciation_issues(
            expected=voice.seed_text,
            transcript=transcript,
            overrides=self.config.pronunciation_overrides,
        )
        corrected = rewrite_with_detected_issues(voice.seed_text, issues)
        if corrected == voice.seed_text:
            return voice
        voice = voice.with_seed_text(corrected)
        self.synthesizer.reset_reference(voice)
        self.synthesizer.prepare_reference(voice)
        return voice

    def _ensure_seed(self, voice: VoiceSpec, document: Document) -> VoiceSpec:
        if voice.seed_text.strip() or voice.reference_audio:
            return voice
        seed = opening_text(document, self.config.reference_max_chars)
        return voice.with_seed_text(seed)

    def _quality_rows(
        self,
        chunks: tuple[Chunk, ...],
        transcripts: dict[str, str],
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for chunk in chunks:
            transcript = transcripts.get(chunk.chunk_id, "")
            ker = kanji_error_rate(chunk.text, transcript)
            rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "synthesis_text": chunk.text_for_synthesis,
                    "transcript": transcript,
                    "kanji_error_rate": ker,
                    "character_error_rate": self._cer(
                        chunk.text_for_synthesis,
                        transcript,
                    ),
                    "passed": ker <= self._kanji_threshold,
                },
            )
        return rows

    def _concatenate(
        self,
        artifacts: tuple[AudioArtifact, ...],
        output_dir: Path,
    ) -> tuple[Path | None, dict[str, tuple[float, float]]]:
        if not _is_audio(artifacts) or sf is None or np is None:
            return None, {}
        sample_rate = artifacts[0].sample_rate or 0
        silence = np.zeros(
            int(sample_rate * self.config.join_silence_seconds),
            dtype=np.float32,
        )
        pieces: list[np.ndarray] = []
        timeline: dict[str, tuple[float, float]] = {}
        cursor = 0.0
        for index, artifact in enumerate(artifacts):
            audio, _ = sf.read(str(artifact.audio_path), dtype="float32")
            duration = len(audio) / sample_rate
            timeline[artifact.chunk_id] = (cursor, cursor + duration)
            pieces.append(audio)
            cursor += duration
            if index < len(artifacts) - 1:
                pieces.append(silence)
                cursor += len(silence) / sample_rate
        concat_path = output_dir / "concat.wav"
        sf.write(concat_path, np.concatenate(pieces), sample_rate)
        return concat_path, timeline

    def _write_outputs(
        self,
        output_dir: Path,
        document: Document,
        voice: VoiceSpec,
        chunks: tuple[Chunk, ...],
        segments: tuple[Segment, ...],
        transcripts: dict[str, str],
        quality_rows: list[dict[str, object]],
        concat_path: Path | None,
        mean_cer: float,
        mean_ker: float,
        *,
        passed: bool,
    ) -> None:
        _write_json(output_dir / "chunks.json", [chunk.to_dict() for chunk in chunks])
        _write_json(
            output_dir / "transcriptions.json",
            [
                {"chunk_id": chunk_id, "text": text}
                for chunk_id, text in transcripts.items()
            ],
        )
        _write_json(
            output_dir / "quality_report.json",
            {
                "passed": passed,
                "max_kanji_error_rate": self._kanji_threshold,
                "mean_kanji_error_rate": mean_ker,
                "mean_character_error_rate": mean_cer,
                "chunks": quality_rows,
            },
        )
        _write_jsonl(
            output_dir / "segments.jsonl",
            [
                {
                    "segment_id": segment.segment_id,
                    "audio": str(segment.audio_path),
                    "text": segment.text,
                    "synthesis_text": segment.synthesis_text,
                    "duration": segment.duration,
                    "sample_rate": segment.sample_rate,
                    "doc_id": document.doc_id,
                    "voice_id": voice.voice_id,
                }
                for segment in segments
            ],
        )
        if concat_path is not None:
            _write_jsonl(
                output_dir / "concat.jsonl",
                [
                    {
                        "segment_id": segment.segment_id,
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text,
                    }
                    for segment in segments
                ],
            )
        _write_json(
            output_dir / "manifest.json",
            {
                "run_dir": str(output_dir),
                "doc_id": document.doc_id,
                "title": document.title,
                "source": document.source,
                "license": "CC BY 4.0",
                "voice_id": voice.voice_id,
                "language": voice.language,
                "num_chunks": len(chunks),
                "num_segments": len(segments),
                "total_duration": _total_duration(segments),
                "passed": passed,
                "mean_kanji_error_rate": mean_ker,
                "mean_character_error_rate": mean_cer,
                "concat_audio": str(concat_path) if concat_path else None,
                "segments_manifest": str(output_dir / "segments.jsonl"),
            },
        )

    def _cer(self, expected: str, actual: str) -> float:
        return character_error_rate(
            expected,
            actual,
            pronunciation_overrides=self.config.pronunciation_overrides,
        )

    @property
    def _kanji_threshold(self) -> float:
        return self.config.quality.max_kanji_error_rate


def _build_segments(
    artifacts: tuple[AudioArtifact, ...],
    timeline: dict[str, tuple[float, float]],
) -> tuple[Segment, ...]:
    segments: list[Segment] = []
    for artifact in artifacts:
        start, end = timeline.get(artifact.chunk_id, (None, None))
        segments.append(
            Segment(
                segment_id=artifact.chunk_id,
                text=artifact.text,
                synthesis_text=artifact.synthesis_text,
                audio_path=artifact.audio_path,
                sample_rate=artifact.sample_rate,
                duration=artifact.duration,
                start=start,
                end=end,
            ),
        )
    return tuple(segments)


def _is_audio(artifacts: tuple[AudioArtifact, ...]) -> bool:
    return bool(artifacts) and all(
        artifact.sample_rate is not None for artifact in artifacts
    )


def _total_duration(segments: tuple[Segment, ...]) -> float | None:
    durations = [segment.duration for segment in segments if segment.duration]
    if not durations:
        return None
    return sum(durations)


def _mean_metric(quality_rows: list[dict[str, object]], key: str) -> float:
    if not quality_rows:
        return 0.0
    total = sum(float(row[key]) for row in quality_rows)
    return total / len(quality_rows)


def _write_json(path: Path, payload: object) -> None:
    # default=str keeps non-JSON values (e.g. datetimes in aozora metadata) safe.
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [json.dumps(row, ensure_ascii=False, default=str) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
