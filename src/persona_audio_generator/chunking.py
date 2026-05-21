"""Split long-form Japanese text into synthesis-sized chunks.

Sentences are packed greedily toward ``target_chars`` without ever exceeding
``max_chars``. Keeping each chunk short avoids the speaking-rate drift that
Qwen3-TTS Base voice clone exhibits on long inputs (QwenLM/Qwen3-TTS #239),
while still producing segments longer than the ~10s clips that dominate the
existing ASR corpus.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from persona_audio_generator.models import Chunk

if TYPE_CHECKING:
    from persona_audio_generator.models import Document

SENTENCE_END = "。．！？!?"
# Closing brackets/quotes that belong to the sentence they terminate.
CLOSERS = "」』）)】〕》’”"
# Intra-sentence break points used when a single sentence exceeds max_chars.
SOFT_BREAK = "、，,；;：:"


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    target_chars: int = 80
    max_chars: int = 100
    min_chars: int = 20
    # Drop the leading reading gloss, e.g. "国の一覧（くにのいちらん）は…" -> the
    # parenthesised reading is otherwise read aloud a second time after the kanji.
    strip_leading_gloss: bool = True

    @classmethod
    def from_mapping(cls, payload: dict[str, object]) -> ChunkingConfig:
        return cls(
            target_chars=int(payload.get("target_chars", 80)),  # type: ignore[arg-type]
            max_chars=int(payload.get("max_chars", 100)),  # type: ignore[arg-type]
            min_chars=int(payload.get("min_chars", 20)),  # type: ignore[arg-type]
            strip_leading_gloss=bool(payload.get("strip_leading_gloss", True)),
        )


@dataclass(frozen=True, slots=True)
class _Span:
    text: str
    start: int
    end: int


def chunk_document(document: Document, config: ChunkingConfig) -> tuple[Chunk, ...]:
    sentences = _split_sentences(document.text)
    spans = _pack(sentences, config)
    return tuple(
        Chunk(
            chunk_id=f"{index + 1:04d}",
            text=span.text,
            start_char=span.start,
            end_char=span.end,
        )
        for index, span in enumerate(spans)
    )


def opening_text(document: Document, max_chars: int) -> str:
    """Return the document opening (whole sentences) trimmed to ``max_chars``.

    Used to bootstrap a short, content-matched reference clip for voice cloning.
    """
    sentences = _split_sentences(document.text)
    if not sentences:
        return document.text[:max_chars].strip()
    collected: list[str] = []
    total = 0
    for sentence in sentences:
        if collected and total + len(sentence.text) > max_chars:
            break
        collected.append(sentence.text)
        total += len(sentence.text)
    opening = "".join(collected)
    return opening[:max_chars] if len(opening) > max_chars else opening


GLOSS_OPENERS = "（("
# A clause/sentence break before any parenthesis means it is not a title gloss.
GLOSS_BLOCKERS = frozenset("。．！？、，；;\n.,!?")


def strip_leading_gloss(text: str) -> str:
    """Remove a leading reading gloss, e.g. ``地理（ちり、英: Geography）`` -> ``地理``.

    Only the parenthesis that directly follows the opening term (no clause break
    in between) is removed, so mid-sentence parentheses such as ``よくある（…）``
    are left intact. Nested same-width parentheses are handled.
    """
    stripped = text.lstrip()
    offset = len(text) - len(stripped)
    open_index: int | None = None
    for index, char in enumerate(stripped):
        if char in GLOSS_OPENERS:
            open_index = index
            break
        if char in GLOSS_BLOCKERS:
            return text
    if open_index is None:
        return text
    open_char = stripped[open_index]
    close_char = "）" if open_char == "（" else ")"
    depth = 0
    for index in range(open_index, len(stripped)):
        char = stripped[index]
        if char == open_char:
            depth += 1
        elif char == close_char:
            depth -= 1
            if depth == 0:
                rebuilt = stripped[:open_index] + stripped[index + 1 :]
                return text[:offset] + rebuilt
    return text


def _split_sentences(text: str) -> tuple[_Span, ...]:
    spans: list[_Span] = []
    start: int | None = None
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == "\n":
            _emit(spans, text, start, index)
            start = None
            index += 1
            continue
        if start is None and not char.isspace():
            start = index
        if char in SENTENCE_END:
            cursor = index + 1
            while cursor < length and (
                text[cursor] in SENTENCE_END or text[cursor] in CLOSERS
            ):
                cursor += 1
            begin = start if start is not None else index
            _emit(spans, text, begin, cursor)
            start = None
            index = cursor
            continue
        index += 1
    _emit(spans, text, start, length)
    return tuple(spans)


def _emit(spans: list[_Span], text: str, start: int | None, end: int) -> None:
    if start is None:
        return
    span = _strip_span(text, start, end)
    if span is not None:
        spans.append(span)


def _strip_span(text: str, start: int, end: int) -> _Span | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return _Span(text=text[start:end], start=start, end=end)


def _pack(sentences: tuple[_Span, ...], config: ChunkingConfig) -> tuple[_Span, ...]:
    chunks: list[_Span] = []
    current: _Span | None = None
    for sentence in sentences:
        if len(sentence.text) > config.max_chars:
            if current is not None:
                chunks.append(current)
                current = None
            chunks.extend(_split_oversize(sentence, config))
            continue
        if current is None:
            current = sentence
            continue
        merged_len = len(current.text) + len(sentence.text)
        if merged_len <= config.max_chars and len(current.text) < config.target_chars:
            current = _Span(
                text=current.text + sentence.text,
                start=current.start,
                end=sentence.end,
            )
        else:
            chunks.append(current)
            current = sentence
    if current is not None:
        chunks.append(current)
    return _merge_short(chunks, config)


def _split_oversize(sentence: _Span, config: ChunkingConfig) -> tuple[_Span, ...]:
    pieces = _split_on_soft_breaks(sentence)
    packed: list[_Span] = []
    current: _Span | None = None
    for piece in pieces:
        if len(piece.text) > config.max_chars:
            if current is not None:
                packed.append(current)
                current = None
            packed.extend(_hard_split(piece, config.max_chars))
            continue
        if current is None:
            current = piece
        elif len(current.text) + len(piece.text) <= config.max_chars:
            current = _Span(
                text=current.text + piece.text,
                start=current.start,
                end=piece.end,
            )
        else:
            packed.append(current)
            current = piece
    if current is not None:
        packed.append(current)
    return tuple(packed)


def _split_on_soft_breaks(sentence: _Span) -> tuple[_Span, ...]:
    pieces: list[_Span] = []
    piece_start = 0
    text = sentence.text
    for offset, char in enumerate(text):
        if char in SOFT_BREAK:
            pieces.append(
                _Span(
                    text=text[piece_start : offset + 1],
                    start=sentence.start + piece_start,
                    end=sentence.start + offset + 1,
                ),
            )
            piece_start = offset + 1
    if piece_start < len(text):
        pieces.append(
            _Span(
                text=text[piece_start:],
                start=sentence.start + piece_start,
                end=sentence.end,
            ),
        )
    return tuple(pieces)


def _hard_split(piece: _Span, max_chars: int) -> tuple[_Span, ...]:
    text = piece.text
    return tuple(
        _Span(
            text=text[offset : offset + max_chars],
            start=piece.start + offset,
            end=piece.start + min(offset + max_chars, len(text)),
        )
        for offset in range(0, len(text), max_chars)
    )


def _merge_short(chunks: list[_Span], config: ChunkingConfig) -> tuple[_Span, ...]:
    if not chunks:
        return ()
    merged: list[_Span] = []
    for chunk in chunks:
        if (
            merged
            and len(merged[-1].text) < config.min_chars
            and len(merged[-1].text) + len(chunk.text) <= config.max_chars
        ):
            previous = merged.pop()
            merged.append(
                _Span(
                    text=previous.text + chunk.text,
                    start=previous.start,
                    end=chunk.end,
                ),
            )
        else:
            merged.append(chunk)
    return tuple(merged)
