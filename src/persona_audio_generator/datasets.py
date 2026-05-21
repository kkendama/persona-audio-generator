"""Loaders for the source persona and text datasets (both CC BY 4.0).

The ``datasets`` library is imported lazily (install with ``uv sync --extra
data``). aozorabunko-clean mixes modern (新字新仮名) and historical (旧字旧仮名)
orthography; only modern works are kept by default because MeCab readings and
TTS both break on historical kana.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from persona_audio_generator.models import Document, Persona

if TYPE_CHECKING:
    from collections.abc import Iterator

AOZORA_DATASET = "globis-university/aozorabunko-clean"
WIKI_DATASET = "Kendamarron/filtered_wiki_ja"
NEMOTRON_DATASET = "nvidia/Nemotron-Personas-Japan"
MODERN_ORTHOGRAPHY = "新字新仮名"


def load_aozora_documents(
    limit: int | None = None,
    *,
    modern_only: bool = True,
    max_chars: int | None = None,
    split: str = "train",
) -> Iterator[Document]:
    dataset = _load_dataset(AOZORA_DATASET, split=split, streaming=True)
    yielded = 0
    for row in dataset:
        meta = dict(row.get("meta") or {})
        if modern_only and meta.get("文字遣い種別") != MODERN_ORTHOGRAPHY:
            continue
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        if max_chars is not None:
            text = text[:max_chars]
        work_id = str(meta.get("作品ID", yielded))
        yield Document(
            doc_id=f"aozora_{work_id}",
            title=str(meta.get("作品名", "")),
            text=text,
            source=f"{AOZORA_DATASET}:{work_id}",
            metadata=meta,
        )
        yielded += 1
        if limit is not None and yielded >= limit:
            return


def load_wiki_documents(
    limit: int | None = None,
    *,
    max_chars: int | None = None,
    min_chars: int = 200,
    split: str = "train",
) -> Iterator[Document]:
    """Modern Japanese Wikipedia articles -- read far more reliably than the
    literary, often archaic readings in aozorabunko.
    """
    dataset = _load_dataset(WIKI_DATASET, split=split, streaming=True)
    yielded = 0
    for index, row in enumerate(dataset):
        text = str(row.get("text", "")).strip()
        if len(text) < min_chars:
            continue
        if max_chars is not None:
            text = text[:max_chars]
        title = text.split("\n", 1)[0][:40]
        yield Document(
            doc_id=f"wiki_{index}",
            title=title,
            text=text,
            source=WIKI_DATASET,
            metadata={"score": row.get("score")},
        )
        yielded += 1
        if limit is not None and yielded >= limit:
            return


def load_personas(
    limit: int | None = None,
    *,
    split: str = "train",
) -> Iterator[Persona]:
    dataset = _load_dataset(NEMOTRON_DATASET, split=split, streaming=True)
    for index, row in enumerate(dataset):
        yield Persona.from_mapping(dict(row))
        if limit is not None and index + 1 >= limit:
            return


def _load_dataset(path: str, **kwargs: Any) -> Any:
    try:
        datasets = importlib.import_module("datasets")
    except ImportError as exc:
        msg = (
            "Dataset loading requires the 'datasets' library. "
            "Install the data extra (uv sync --extra data)."
        )
        raise RuntimeError(msg) from exc
    return datasets.load_dataset(path, **kwargs)
