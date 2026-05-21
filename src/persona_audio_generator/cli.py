"""Command line interface for long-form reading synthesis.

``read``  synthesizes one document with one configured voice.
``batch`` pairs aozorabunko-clean documents with Nemotron personas and writes a
          dataset manifest plus a combined per-segment manifest for ASR training.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from persona_audio_generator.asr import (
    DryRunTranscriber,
    Transcriber,
    WhisperTranscriber,
)
from persona_audio_generator.config import (
    DEFAULT_CONFIG_PATH,
    PipelineConfig,
    load_config,
)
from persona_audio_generator.datasets import (
    load_aozora_documents,
    load_personas,
    load_wiki_documents,
)
from persona_audio_generator.models import Document
from persona_audio_generator.persona_voice import resolve_voice
from persona_audio_generator.pipeline import ReadingPipeline, ReadingRun
from persona_audio_generator.tts import (
    DryRunReadingSynthesizer,
    QwenReadingSynthesizer,
    ReadingSynthesizer,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "batch":
        return _run_batch(args, config)
    return _run_read(args, config)


def _run_read(args: argparse.Namespace, config: PipelineConfig) -> int:
    document = _load_document(args)
    voice = config.voice(args.voice)
    pipeline = _pipeline(args, config, args.output / "references")
    run = pipeline.run(document, voice, args.output)
    sys.stdout.write(_run_summary(run) + "\n")
    return 0


def _run_batch(args: argparse.Namespace, config: PipelineConfig) -> int:
    if args.text_source == "wiki":
        documents = load_wiki_documents(args.num_docs, max_chars=args.doc_max_chars)
    else:
        documents = load_aozora_documents(
            args.num_docs,
            modern_only=not args.include_historical,
            max_chars=args.doc_max_chars,
        )
    personas = load_personas(args.num_docs)

    pipeline = _pipeline(args, config, args.output / "references")
    runs: list[ReadingRun] = []
    # One persona and one document at a time, in lockstep: build that persona's
    # reference (base) voice, then produce a single reading before moving on.
    for index, (persona, document) in enumerate(
        zip(personas, documents, strict=False),
    ):
        voice = resolve_voice(persona, config.persona_voice)
        voice = dataclasses.replace(
            voice,
            voice_id=f"{voice.voice_id}__{document.doc_id}",
        )
        run_dir = args.output / f"{index + 1:04d}_{document.doc_id}"
        run = pipeline.run(document, voice, run_dir)
        runs.append(run)
        sys.stdout.write(_run_summary(run) + "\n")

    if not runs:
        msg = "no documents or personas were loaded"
        raise RuntimeError(msg)
    _write_dataset_manifest(args.output, runs)
    sys.stdout.write(
        f"wrote dataset manifest for {len(runs)} runs to {args.output}\n",
    )
    # `datasets` streaming loads aiohttp, whose background thread aborts the
    # interpreter (PyGILState) at finalization on CPython 3.13. Flush all output
    # and hard-exit so the CLI returns a clean exit code after writing results.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthesize long-form reading audio with a consistent voice.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    read = subparsers.add_parser("read", help="Synthesize a single document.")
    read.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    read.add_argument("--output", type=Path, default=Path("data/runs/dry_run"))
    source = read.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", type=str, help="Text to read aloud.")
    source.add_argument("--text-file", type=Path, help="UTF-8 file to read aloud.")
    read.add_argument("--doc-id", type=str, default="doc")
    read.add_argument("--title", type=str, default="")
    read.add_argument("--source", type=str, default="")
    read.add_argument("--voice", type=str, default=None)
    _add_engine_args(read)

    batch = subparsers.add_parser(
        "batch",
        help="Generate a dataset from aozorabunko-clean and Nemotron personas.",
    )
    batch.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    batch.add_argument("--output", type=Path, default=Path("data/runs/batch"))
    batch.add_argument(
        "--text-source",
        choices=("aozora", "wiki"),
        default="aozora",
        help="Document source: aozorabunko-clean or filtered_wiki_ja.",
    )
    batch.add_argument(
        "--num-docs",
        type=int,
        default=2,
        help="Number of persona-document pairs (one reading each).",
    )
    batch.add_argument("--doc-max-chars", type=int, default=2000)
    batch.add_argument("--include-historical", action="store_true")
    _add_engine_args(batch)
    return parser


def _add_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--speech-engine",
        choices=("dry-run", "qwen"),
        default="dry-run",
    )
    parser.add_argument(
        "--asr-engine",
        choices=("dry-run", "whisper"),
        default="dry-run",
    )


def _pipeline(
    args: argparse.Namespace,
    config: PipelineConfig,
    references_dir: Path,
) -> ReadingPipeline:
    synthesizer = _synthesizer(args.speech_engine, config, references_dir)
    transcriber = _transcriber(args.asr_engine, config)
    return ReadingPipeline(
        config=config,
        synthesizer=synthesizer,
        transcriber=transcriber,
    )


def _load_document(args: argparse.Namespace) -> Document:
    if args.text_file is not None:
        text = args.text_file.read_text(encoding="utf-8")
        source = args.source or str(args.text_file)
    else:
        text = args.text
        source = args.source
    return Document(
        doc_id=args.doc_id,
        title=args.title or args.doc_id,
        text=text,
        source=source,
    )


def _synthesizer(
    name: str,
    config: PipelineConfig,
    references_dir: Path,
) -> ReadingSynthesizer:
    if name == "dry-run":
        return DryRunReadingSynthesizer()
    return QwenReadingSynthesizer(config.tts, references_dir)


def _transcriber(name: str, config: PipelineConfig) -> Transcriber:
    if name == "dry-run":
        return DryRunTranscriber()
    return WhisperTranscriber(config.asr)


def _run_summary(run: ReadingRun) -> str:
    return (
        f"doc={run.document.doc_id} voice={run.voice.voice_id} "
        f"segments={len(run.segments)} "
        f"kanji_er={run.mean_kanji_error_rate:.3f} "
        f"cer={run.mean_character_error_rate:.3f} "
        f"passed={run.passed} manifest={run.manifest_path}"
    )


def _write_dataset_manifest(output: Path, runs: list[ReadingRun]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    run_rows = [
        {
            "doc_id": run.document.doc_id,
            "title": run.document.title,
            "source": run.document.source,
            "voice_id": run.voice.voice_id,
            "run_dir": str(run.run_dir),
            "num_segments": len(run.segments),
            "mean_character_error_rate": run.mean_character_error_rate,
            "passed": run.passed,
        }
        for run in runs
    ]
    (output / "dataset_manifest.json").write_text(
        json.dumps(
            {"license": "CC BY 4.0", "num_runs": len(runs), "runs": run_rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    segment_lines = [
        json.dumps(
            {
                "audio": str(segment.audio_path),
                "text": segment.text,
                "duration": segment.duration,
                "doc_id": run.document.doc_id,
                "voice_id": run.voice.voice_id,
            },
            ensure_ascii=False,
        )
        for run in runs
        for segment in run.segments
    ]
    (output / "dataset_segments.jsonl").write_text(
        "\n".join(segment_lines) + "\n",
        encoding="utf-8",
    )
