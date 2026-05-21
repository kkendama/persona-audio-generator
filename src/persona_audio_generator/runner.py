"""Resumable batch generation helpers (used by the Colab notebook).

A run is split into a fixed, ordered list of (persona, document) ``pairs`` saved
to ``pairs.jsonl``. Generation skips any pair whose output already exists, so a
session that pulls a partially-finished output directory from the Hugging Face
Hub continues exactly where it left off. Hub upload itself lives in the
notebook (it needs a token); everything here is pure and offline-testable.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from persona_audio_generator.models import Document, Persona
from persona_audio_generator.persona_voice import resolve_voice

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from persona_audio_generator.models import VoiceSpec
    from persona_audio_generator.persona_voice import PersonaVoiceConfig
    from persona_audio_generator.pipeline import ReadingPipeline


def build_pairs(
    text_source: str,
    count: int,
    *,
    doc_max_chars: int = 2000,
    persona_split: str = "train",
) -> list[dict[str, Any]]:
    """Stream ``count`` documents and personas and zip them 1:1, in order."""
    from persona_audio_generator.datasets import (  # noqa: PLC0415
        load_aozora_documents,
        load_personas,
        load_wiki_documents,
    )

    if text_source == "wiki":
        documents = load_wiki_documents(count, max_chars=doc_max_chars)
    elif text_source == "aozora":
        documents = load_aozora_documents(count, max_chars=doc_max_chars)
    else:
        msg = f"unknown text_source: {text_source}"
        raise ValueError(msg)
    personas = load_personas(count, split=persona_split)

    pairs: list[dict[str, Any]] = []
    for index, (persona, document) in enumerate(
        zip(personas, documents, strict=False),
    ):
        pairs.append(
            {
                "index": index,
                "doc_id": document.doc_id,
                "title": document.title,
                "text": document.text,
                "source": document.source,
                "persona": persona.to_dict(),
            },
        )
    return pairs


def save_pairs(pairs: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(pair, ensure_ascii=False) for pair in pairs]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_pairs(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_dir_name(pair: dict[str, Any]) -> str:
    return f"{int(pair['index']):05d}_{pair['doc_id']}"


def pair_to_inputs(
    pair: dict[str, Any],
    persona_voice_config: PersonaVoiceConfig,
) -> tuple[Document, VoiceSpec]:
    persona = Persona(**pair["persona"])
    voice = resolve_voice(persona, persona_voice_config)
    voice = replace(voice, voice_id=f"{voice.voice_id}__{pair['doc_id']}")
    document = Document(
        doc_id=pair["doc_id"],
        title=pair["title"],
        text=pair["text"],
        source=pair["source"],
    )
    return document, voice


def iter_pending(
    pairs: list[dict[str, Any]],
    out_dir: Path,
) -> Iterator[tuple[dict[str, Any], Path]]:
    """Yield (pair, run_dir) for pairs whose output is not yet complete."""
    for pair in pairs:
        run_dir = out_dir / run_dir_name(pair)
        if (run_dir / "manifest.json").exists():
            continue
        yield pair, run_dir


def run_pending_pairs(
    pairs: list[dict[str, Any]],
    out_dir: Path,
    pipeline: ReadingPipeline,
    persona_voice_config: PersonaVoiceConfig,
    *,
    after_run: Callable[[int, dict[str, Any], Path], None] | None = None,
) -> int:
    """Generate every incomplete pair and return the completed-run count.

    Resume is intentionally document-level: a pair is complete only after
    ``manifest.json`` is written. If Colab stops mid-document, that document is
    regenerated on the next run while completed documents are skipped.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    completed = write_dataset_manifest(out_dir)
    for pair, run_dir in iter_pending(pairs, out_dir):
        document, voice = pair_to_inputs(pair, persona_voice_config)
        pipeline.run(document, voice, run_dir)
        completed = write_dataset_manifest(out_dir)
        if after_run is not None:
            after_run(completed, pair, run_dir)
    return completed


def write_dataset_manifest(out_dir: Path) -> int:
    """Aggregate every completed run into dataset_manifest.json / .jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    segment_lines: list[str] = []
    for run_dir in sorted(out_dir.iterdir()):
        manifest = run_dir / "manifest.json"
        if not manifest.is_file():
            continue
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        runs.append(
            {
                "doc_id": payload.get("doc_id"),
                "title": payload.get("title"),
                "voice_id": payload.get("voice_id"),
                "run_dir": str(run_dir),
                "num_segments": payload.get("num_segments"),
                "total_duration": payload.get("total_duration"),
                "mean_kanji_error_rate": payload.get("mean_kanji_error_rate"),
                "passed": payload.get("passed"),
            },
        )
        segments = run_dir / "segments.jsonl"
        if segments.is_file():
            segment_lines.extend(segments.read_text(encoding="utf-8").splitlines())

    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(
            {"num_runs": len(runs), "license": "CC BY 4.0", "runs": runs},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    body = "\n".join(segment_lines)
    (out_dir / "dataset_segments.jsonl").write_text(
        body + "\n" if body else "",
        encoding="utf-8",
    )
    return len(runs)
