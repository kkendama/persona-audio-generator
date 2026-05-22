"""Tests for short clip packing from generated audio segments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from persona_audio_generator.short_clips import (
    DATASET_CLIPS_JSONL,
    DATASET_CLIPS_MANIFEST,
    remove_long_concat_for_run,
    write_dataset_short_clip_manifest,
    write_short_clips_for_run,
)

SAMPLE_RATE = 1000


def test_write_short_clips_packs_segments_up_to_limit(tmp_path: Path) -> None:
    _write_run(tmp_path, [10.0, 10.0, 9.0])

    clips = write_short_clips_for_run(
        tmp_path,
        max_duration_seconds=30.0,
        join_silence_seconds=0.5,
    )

    assert len(clips) == 1
    assert clips[0]["num_segments"] == 3
    assert clips[0]["duration"] == pytest.approx(30.0)
    assert Path(str(clips[0]["audio"])).exists()


def test_write_short_clips_starts_new_clip_before_limit(tmp_path: Path) -> None:
    _write_run(tmp_path, [12.0, 12.0, 12.0])

    clips = write_short_clips_for_run(
        tmp_path,
        max_duration_seconds=30.0,
        join_silence_seconds=0.5,
    )

    assert [clip["num_segments"] for clip in clips] == [2, 1]
    assert max(float(clip["duration"]) for clip in clips) <= 30.0
    rows = [
        json.loads(line)
        for line in (tmp_path / "short_clips.jsonl").read_text("utf-8").splitlines()
    ]
    assert [row["segment_ids"] for row in rows] == [["0001", "0002"], ["0003"]]


def test_write_short_clips_rejects_oversize_source_segment(tmp_path: Path) -> None:
    _write_run(tmp_path, [31.0])

    with pytest.raises(ValueError, match=r"longer than the 30\.000s clip limit"):
        write_short_clips_for_run(tmp_path, max_duration_seconds=30.0)


def test_write_dataset_short_clip_manifest_aggregates_runs(tmp_path: Path) -> None:
    run_dir = tmp_path / "00000_doc"
    _write_run(run_dir, [4.0, 4.0])
    write_short_clips_for_run(run_dir, max_duration_seconds=30.0)

    completed = write_dataset_short_clip_manifest(tmp_path)

    assert completed == 1
    manifest = json.loads((tmp_path / DATASET_CLIPS_MANIFEST).read_text("utf-8"))
    assert manifest["num_runs"] == 1
    assert manifest["runs"][0]["num_short_clips"] == 1
    assert (tmp_path / DATASET_CLIPS_JSONL).read_text("utf-8").strip()


def test_remove_long_concat_for_run_deletes_long_audio(tmp_path: Path) -> None:
    _write_run(tmp_path, [4.0])
    (tmp_path / "concat.wav").write_bytes(b"placeholder")
    (tmp_path / "concat.jsonl").write_text("", encoding="utf-8")

    remove_long_concat_for_run(tmp_path)

    assert not (tmp_path / "concat.wav").exists()
    assert not (tmp_path / "concat.jsonl").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text("utf-8"))
    assert manifest["concat_audio"] is None


def _write_run(run_dir: Path, durations: list[float]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    segments_dir = run_dir / "segments"
    segments_dir.mkdir()
    segment_rows = []
    for index, duration in enumerate(durations, start=1):
        segment_id = f"{index:04d}"
        audio_path = segments_dir / f"{segment_id}.wav"
        audio = np.zeros(int(SAMPLE_RATE * duration), dtype=np.float32)
        sf.write(audio_path, audio, SAMPLE_RATE)
        segment_rows.append(
            {
                "segment_id": segment_id,
                "audio": str(audio_path),
                "text": f"本文{index}。",
                "synthesis_text": f"本文{index}。",
                "duration": duration,
                "sample_rate": SAMPLE_RATE,
                "doc_id": "doc",
                "voice_id": "voice",
            },
        )
    (run_dir / "segments.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in segment_rows) + "\n",
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "doc_id": "doc",
                "title": "title",
                "voice_id": "voice",
                "passed": True,
                "concat_audio": str(run_dir / "concat.wav"),
            },
        ),
        encoding="utf-8",
    )
