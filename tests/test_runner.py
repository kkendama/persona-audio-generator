"""Tests for Colab/resume batch helpers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from persona_audio_generator import datasets
from persona_audio_generator.asr import DryRunTranscriber
from persona_audio_generator.chunking import ChunkingConfig
from persona_audio_generator.config import (
    ASRConfig,
    PipelineConfig,
    QualityConfig,
    TTSConfig,
)
from persona_audio_generator.models import Document, Persona
from persona_audio_generator.pipeline import ReadingPipeline
from persona_audio_generator.runner import (
    build_pairs,
    iter_pending,
    pair_to_inputs,
    run_dir_name,
    run_pending_pairs,
    write_dataset_manifest,
)
from persona_audio_generator.tts import DryRunReadingSynthesizer

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _config() -> PipelineConfig:
    return PipelineConfig(
        tts=TTSConfig(),
        asr=ASRConfig(),
        quality=QualityConfig(),
        chunking=ChunkingConfig(target_chars=20, max_chars=30, min_chars=1),
        voices=(),
        reference_max_chars=20,
    )


def test_build_pairs_keeps_document_and_persona_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    documents = [
        Document(
            doc_id="wiki_10",
            title="記事",
            text="これはWikipedia記事です。",
            source="wiki",
        ),
    ]
    personas = [
        Persona(
            persona_id="persona_1",
            sex="女",
            age=42,
            description="落ち着いた話者。",
        ),
    ]

    def load_wiki_documents_stub(
        _count: int,
        *,
        max_chars: int | None = None,
    ) -> object:
        assert max_chars == 2000
        return iter(documents)

    def load_aozora_documents_stub(
        _count: int,
        *,
        max_chars: int | None = None,
    ) -> object:
        assert max_chars is None
        return iter(())

    def load_personas_stub(
        _count: int,
        *,
        split: str = "train",
    ) -> object:
        assert split == "train"
        return iter(personas)

    monkeypatch.setattr(
        datasets,
        "load_wiki_documents",
        load_wiki_documents_stub,
    )
    monkeypatch.setattr(
        datasets,
        "load_aozora_documents",
        load_aozora_documents_stub,
    )
    monkeypatch.setattr(
        datasets,
        "load_personas",
        load_personas_stub,
    )

    pairs = build_pairs("wiki", 1)

    assert pairs[0]["doc_id"] == "wiki_10"
    assert pairs[0]["persona"]["persona_id"] == "persona_1"


def test_iter_pending_skips_runs_with_manifest(tmp_path: Path) -> None:
    pairs = [
        {"index": 0, "doc_id": "done"},
        {"index": 1, "doc_id": "todo"},
    ]
    completed = tmp_path / run_dir_name(pairs[0])
    completed.mkdir()
    (completed / "manifest.json").write_text("{}", encoding="utf-8")

    pending = list(iter_pending(pairs, tmp_path))

    assert [pair["doc_id"] for pair, _ in pending] == ["todo"]


def test_pair_to_inputs_resolves_persona_voice_id() -> None:
    pair = {
        "index": 0,
        "doc_id": "wiki_10",
        "title": "記事",
        "text": "これはWikipedia記事です。",
        "source": "wiki",
        "persona": Persona(persona_id="persona_1", description="説明。").to_dict(),
    }

    document, voice = pair_to_inputs(pair, _config().persona_voice)

    assert document.doc_id == "wiki_10"
    assert voice.voice_id == "persona_1__wiki_10"
    assert voice.instruct == "説明。"


def test_run_pending_pairs_writes_dataset_manifest(tmp_path: Path) -> None:
    config = _config()
    pipeline = ReadingPipeline(
        config,
        DryRunReadingSynthesizer(),
        DryRunTranscriber(),
    )
    pairs = [
        {
            "index": 0,
            "doc_id": "wiki_10",
            "title": "記事",
            "text": "これはWikipedia記事です。短い記事です。",
            "source": "wiki",
            "persona": Persona(persona_id="persona_1", description="説明。").to_dict(),
        },
    ]
    callbacks: list[tuple[int, str]] = []

    completed = run_pending_pairs(
        pairs,
        tmp_path,
        pipeline,
        config.persona_voice,
        after_run=lambda count, pair, _run_dir: callbacks.append(
            (count, str(pair["doc_id"])),
        ),
    )

    assert completed == 1
    assert callbacks == [(1, "wiki_10")]
    manifest = json.loads((tmp_path / "dataset_manifest.json").read_text("utf-8"))
    assert manifest["num_runs"] == 1
    assert (tmp_path / "dataset_segments.jsonl").read_text("utf-8").strip()


def test_write_dataset_manifest_handles_empty_directory(tmp_path: Path) -> None:
    completed = write_dataset_manifest(tmp_path)

    assert completed == 0
    assert (
        json.loads((tmp_path / "dataset_manifest.json").read_text("utf-8"))["num_runs"]
        == 0
    )
