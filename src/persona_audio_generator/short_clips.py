"""Build <=N-second clip artifacts from completed reading runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf

if TYPE_CHECKING:
    from numpy.typing import NDArray

SECONDS_EPSILON = 1e-6
DEFAULT_MAX_DURATION_SECONDS = 30.0
DEFAULT_CLIP_DIR_NAME = "short_clips"
RUN_CLIPS_JSONL = "short_clips.jsonl"
RUN_CLIPS_MANIFEST = "short_clips_manifest.json"
DATASET_CLIPS_JSONL = "dataset_short_clips.jsonl"
DATASET_CLIPS_MANIFEST = "dataset_short_clips_manifest.json"


def write_short_clips_for_run(
    run_dir: Path,
    *,
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS,
    join_silence_seconds: float = 0.5,
    clip_dir_name: str = DEFAULT_CLIP_DIR_NAME,
) -> list[dict[str, Any]]:
    """Concatenate generated segments into clips capped at ``max_duration_seconds``.

    A single source segment is never split because the transcript would no longer
    line up with the audio. If any one segment is already too long, the caller
    should regenerate the run with smaller chunking limits.
    """
    _validate_clip_options(max_duration_seconds, join_silence_seconds)

    segment_rows = _read_jsonl(run_dir / "segments.jsonl")
    clips_dir = run_dir / clip_dir_name
    clips_dir.mkdir(parents=True, exist_ok=True)
    _remove_stale_clips(clips_dir)
    clips = _pack_short_clips(
        run_dir,
        clips_dir,
        segment_rows,
        max_duration_seconds,
        join_silence_seconds,
    )

    _write_jsonl(run_dir / RUN_CLIPS_JSONL, clips)
    _write_json(run_dir / RUN_CLIPS_MANIFEST, _run_summary(run_dir, clips))
    return clips


def write_dataset_short_clip_manifest(out_dir: Path) -> int:
    """Aggregate per-run short clip manifests into dataset-level files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict[str, Any]] = []
    clip_lines: list[str] = []
    for run_dir in sorted(out_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        run_manifest = run_dir / "manifest.json"
        run_clips_path = run_dir / RUN_CLIPS_JSONL
        if not run_manifest.is_file() or not run_clips_path.is_file():
            continue

        run_payload = json.loads(run_manifest.read_text(encoding="utf-8"))
        clip_rows = _read_jsonl(run_clips_path)
        clip_lines.extend(json.dumps(row, ensure_ascii=False) for row in clip_rows)
        durations = [float(row["duration"]) for row in clip_rows]
        run_rows.append(
            {
                "doc_id": run_payload.get("doc_id"),
                "title": run_payload.get("title"),
                "voice_id": run_payload.get("voice_id"),
                "run_dir": str(run_dir),
                "num_short_clips": len(clip_rows),
                "max_short_clip_duration": max(durations) if durations else None,
                "total_short_clip_duration": sum(durations),
                "passed": run_payload.get("passed"),
            },
        )

    _write_json(
        out_dir / DATASET_CLIPS_MANIFEST,
        {"num_runs": len(run_rows), "license": "CC BY 4.0", "runs": run_rows},
    )
    body = "\n".join(clip_lines)
    (out_dir / DATASET_CLIPS_JSONL).write_text(
        body + "\n" if body else "",
        encoding="utf-8",
    )
    return len(run_rows)


def remove_long_concat_for_run(run_dir: Path) -> None:
    """Remove the long aggregate audio from a run after short clips are written."""
    for name in ("concat.wav", "concat.jsonl"):
        path = run_dir / name
        if path.exists():
            path.unlink()

    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("concat_audio") is None:
        return
    manifest["concat_audio"] = None
    _write_json(manifest_path, manifest)


@dataclass(slots=True)
class _ClipBuffer:
    sample_rate: int | None = None
    shape: tuple[int, ...] | None = None
    pieces: list[NDArray[np.float32]] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    duration: float = 0.0

    @property
    def has_audio(self) -> bool:
        return bool(self.pieces)

    def ensure_compatible(
        self,
        audio: NDArray[np.float32],
        sample_rate: int,
    ) -> None:
        shape = audio.shape[1:]
        if self.sample_rate is None:
            self.sample_rate = sample_rate
            self.shape = shape
            return
        if sample_rate != self.sample_rate or shape != self.shape:
            msg = "all segments in one run must share sample rate and channel shape"
            raise ValueError(msg)

    def added_duration(
        self,
        segment_duration: float,
        join_silence_seconds: float,
    ) -> float:
        silence_duration = join_silence_seconds if self.has_audio else 0.0
        return silence_duration + segment_duration

    def append(
        self,
        row: dict[str, Any],
        audio: NDArray[np.float32],
        segment_duration: float,
        join_silence_seconds: float,
    ) -> None:
        if self.has_audio and join_silence_seconds:
            if self.sample_rate is None:
                msg = "sample rate is required before appending silence"
                raise ValueError(msg)
            self.pieces.append(
                _silence_like(audio, self.sample_rate, join_silence_seconds)
            )
            self.duration += join_silence_seconds
        self.pieces.append(audio)
        self.rows.append(row)
        self.duration += segment_duration

    def reset(self) -> None:
        self.pieces = []
        self.rows = []
        self.duration = 0.0


def _pack_short_clips(
    run_dir: Path,
    clips_dir: Path,
    segment_rows: list[dict[str, Any]],
    max_duration_seconds: float,
    join_silence_seconds: float,
) -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []
    buffer = _ClipBuffer()
    for row in segment_rows:
        audio, sample_rate, duration = _load_segment_audio(row, run_dir)
        _validate_segment_duration(row, duration, max_duration_seconds)
        buffer.ensure_compatible(audio, sample_rate)
        if (
            buffer.has_audio
            and buffer.duration + buffer.added_duration(duration, join_silence_seconds)
            > max_duration_seconds + SECONDS_EPSILON
        ):
            clips.append(
                _write_buffered_clip(
                    run_dir, clips_dir, len(clips) + 1, buffer, max_duration_seconds
                )
            )
            buffer.reset()
        buffer.append(row, audio, duration, join_silence_seconds)

    if buffer.has_audio:
        clips.append(
            _write_buffered_clip(
                run_dir, clips_dir, len(clips) + 1, buffer, max_duration_seconds
            )
        )
    return clips


def _write_buffered_clip(
    run_dir: Path,
    clips_dir: Path,
    clip_number: int,
    buffer: _ClipBuffer,
    max_duration_seconds: float,
) -> dict[str, Any]:
    if buffer.sample_rate is None:
        msg = f"no audio segments found in {run_dir}"
        raise ValueError(msg)
    return _write_clip(
        run_dir,
        clips_dir,
        clip_number,
        buffer.pieces,
        buffer.rows,
        buffer.sample_rate,
        max_duration_seconds,
    )


def _write_clip(
    run_dir: Path,
    clips_dir: Path,
    clip_number: int,
    pieces: list[NDArray[np.float32]],
    rows: list[dict[str, Any]],
    sample_rate: int,
    max_duration_seconds: float,
) -> dict[str, Any]:
    audio = np.concatenate(pieces, axis=0)
    duration = len(audio) / sample_rate
    if duration > max_duration_seconds + SECONDS_EPSILON:
        msg = f"internal clip packing error: wrote {duration:.3f}s clip"
        raise ValueError(msg)

    clip_path = clips_dir / f"concat_part{clip_number:03d}.wav"
    sf.write(clip_path, audio, sample_rate)
    first = rows[0]
    return {
        "clip_id": f"{run_dir.name}_part{clip_number:03d}",
        "audio": str(clip_path),
        "duration": duration,
        "sample_rate": sample_rate,
        "doc_id": first.get("doc_id"),
        "voice_id": first.get("voice_id"),
        "segment_ids": [str(row.get("segment_id")) for row in rows],
        "num_segments": len(rows),
        "text": "".join(str(row.get("text", "")) for row in rows),
        "synthesis_text": "".join(
            str(row.get("synthesis_text") or row.get("text", "")) for row in rows
        ),
        "max_duration_seconds": max_duration_seconds,
    }


def _validate_clip_options(
    max_duration_seconds: float,
    join_silence_seconds: float,
) -> None:
    if max_duration_seconds <= 0:
        msg = "max_duration_seconds must be positive"
        raise ValueError(msg)
    if join_silence_seconds < 0:
        msg = "join_silence_seconds must be zero or positive"
        raise ValueError(msg)


def _load_segment_audio(
    row: dict[str, Any],
    run_dir: Path,
) -> tuple[NDArray[np.float32], int, float]:
    audio_path = _audio_path(row, run_dir)
    audio, sample_rate = sf.read(str(audio_path), dtype="float32")
    sample_rate = int(sample_rate)
    duration = len(audio) / sample_rate
    return audio, sample_rate, duration


def _validate_segment_duration(
    row: dict[str, Any],
    duration: float,
    max_duration_seconds: float,
) -> None:
    if duration <= max_duration_seconds + SECONDS_EPSILON:
        return
    msg = (
        f"segment {row.get('segment_id')} is {duration:.3f}s, "
        f"longer than the {max_duration_seconds:.3f}s clip limit; "
        "reduce chunking max_chars and regenerate this run"
    )
    raise ValueError(msg)


def _run_summary(run_dir: Path, clips: list[dict[str, Any]]) -> dict[str, Any]:
    durations = [float(clip["duration"]) for clip in clips]
    return {
        "run_dir": str(run_dir),
        "num_short_clips": len(clips),
        "max_duration_seconds": max(
            (float(clip["max_duration_seconds"]) for clip in clips),
            default=DEFAULT_MAX_DURATION_SECONDS,
        ),
        "max_clip_duration": max(durations) if durations else None,
        "total_clip_duration": sum(durations),
        "clips_manifest": str(run_dir / RUN_CLIPS_JSONL),
    }


def _audio_path(row: dict[str, Any], run_dir: Path) -> Path:
    audio = row.get("audio")
    if not audio:
        msg = "segments.jsonl row is missing audio"
        raise ValueError(msg)
    path = Path(str(audio))
    if path.exists() or path.is_absolute():
        return path
    return run_dir / path


def _silence_like(
    audio: NDArray[np.float32],
    sample_rate: int,
    seconds: float,
) -> NDArray[np.float32]:
    frames = int(sample_rate * seconds)
    shape = (frames, *audio.shape[1:])
    return np.zeros(shape, dtype=np.float32)


def _remove_stale_clips(clips_dir: Path) -> None:
    for path in clips_dir.glob("concat_part*.wav"):
        path.unlink()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        msg = f"missing JSONL file: {path}"
        raise FileNotFoundError(msg)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    body = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(body + "\n" if body else "", encoding="utf-8")
