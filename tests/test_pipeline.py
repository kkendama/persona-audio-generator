"""End-to-end dry-run tests for the reading pipeline."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from persona_audio_generator.asr import DryRunTranscriber, Transcription
from persona_audio_generator.chunking import ChunkingConfig
from persona_audio_generator.config import (
    ASRConfig,
    PipelineConfig,
    QualityConfig,
    TTSConfig,
)
from persona_audio_generator.models import Document, VoiceSpec
from persona_audio_generator.pipeline import ReadingPipeline
from persona_audio_generator.tts import DryRunReadingSynthesizer

if TYPE_CHECKING:
    from pathlib import Path

    from persona_audio_generator.tts import AudioArtifact


def _config(**overrides: object) -> PipelineConfig:
    return PipelineConfig(
        tts=TTSConfig(),
        asr=ASRConfig(),
        quality=QualityConfig(**overrides),
        chunking=ChunkingConfig(target_chars=20, max_chars=30, min_chars=1),
        voices=(
            VoiceSpec(
                voice_id="narrator_a",
                speaker="Ono_Anna",
                instruct="calm narration",
            ),
        ),
        pronunciation_overrides={"日本橋": "にほんばし"},
        reference_max_chars=20,
    )


def _document() -> Document:
    text = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。"
    return Document(doc_id="wagahai", title="吾輩は猫である", text=text)


def _pipeline(config: PipelineConfig) -> ReadingPipeline:
    return ReadingPipeline(config, DryRunReadingSynthesizer(), DryRunTranscriber())


def test_dry_run_writes_segments_and_manifest(tmp_path: Path) -> None:
    config = _config()
    run = _pipeline(config).run(_document(), config.voice(), tmp_path)

    assert run.segments
    assert run.passed
    for name in ("chunks.json", "document.json", "voice.json", "manifest.json"):
        assert (tmp_path / name).exists()

    rows = [
        json.loads(line)
        for line in (tmp_path / "segments.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(rows) == len(run.segments)
    assert all(row["doc_id"] == "wagahai" for row in rows)
    assert all(row["text"] for row in rows)


def test_seed_text_bootstrapped_from_opening(tmp_path: Path) -> None:
    config = _config()
    run = _pipeline(config).run(_document(), config.voice(), tmp_path)
    assert run.voice.seed_text.startswith("吾輩は猫である。")
    assert len(run.voice.seed_text) <= 20


def test_dry_run_skips_concat_audio(tmp_path: Path) -> None:
    config = _config()
    run = _pipeline(config).run(_document(), config.voice(), tmp_path)
    assert run.concat_path is None
    assert not (tmp_path / "concat.wav").exists()


def test_segment_text_preserves_kanji_ground_truth(tmp_path: Path) -> None:
    config = _config()
    run = _pipeline(config).run(_document(), config.voice(), tmp_path)
    joined = "".join(segment.text for segment in run.segments)
    assert "吾輩" in joined
    assert "猫" in joined


class _MisreadTranscriber:
    """Returns a transcript that drops the '日本橋' kanji on the first pass."""

    def __init__(self) -> None:
        self.calls = 0

    def transcribe_artifacts(
        self,
        artifacts: tuple[AudioArtifact, ...],
    ) -> tuple[Transcription, ...]:
        self.calls += 1
        first_pass = self.calls == 1
        result = []
        for artifact in artifacts:
            text = artifact.synthesis_text
            if first_pass and "日本橋" in text:
                text = text.replace("日本橋", "")
            result.append(Transcription(chunk_id=artifact.chunk_id, text=text))
        return tuple(result)

    def transcribe_path(self, audio_path: Path) -> str:  # noqa: ARG002
        return ""


def test_misread_kanji_rewritten_to_kana(tmp_path: Path) -> None:
    pytest.importorskip("fugashi")
    config = _config(max_character_error_rate=0.05, max_regeneration_attempts=1)
    document = Document(doc_id="d", title="t", text="日本橋を渡る。")
    pipeline = ReadingPipeline(
        config,
        DryRunReadingSynthesizer(),
        _MisreadTranscriber(),
    )
    run = pipeline.run(document, config.voice(), tmp_path)

    chunk = run.chunks[0]
    assert chunk.text == "日本橋を渡る。"  # ground-truth label keeps kanji
    assert chunk.synthesis_text is not None
    assert "日本橋" not in chunk.synthesis_text  # misread kanji rewritten to reading
    assert "にほんばし" in chunk.synthesis_text  # via pronunciation override
