"""Text rewriting helpers for Japanese TTS pronunciation stability.

Misread kanji are detected from the ASR diff and rewritten to their hiragana
reading only at the spans that differ, leaving the rest of the text untouched.
``fugashi`` is imported lazily so the dry-run path needs no MeCab dictionary.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any

KANJI_PATTERN = re.compile(r"[㐀-鿿]")
PUNCTUATION_PATTERN = re.compile(
    r"[\s、。，．！？!?"
    r"「」『』（）()\[\]{}・,.]+",
)


@dataclass(frozen=True, slots=True)
class PronunciationIssue:
    expected_fragment: str
    transcript_fragment: str
    suggested_fragment: str
    reason: str
    expected_start: int | None = None
    expected_end: int | None = None


def normalize_for_compare(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return PUNCTUATION_PATTERN.sub("", normalized)


def contains_kanji(text: str) -> bool:
    return bool(KANJI_PATTERN.search(text))


def apply_pronunciation_overrides(text: str, overrides: dict[str, str]) -> str:
    output = text
    for source, target in sorted(
        overrides.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if source and target:
            output = output.replace(source, target)
    return output


def detect_pronunciation_issues(
    expected: str,
    transcript: str,
    overrides: dict[str, str],
) -> tuple[PronunciationIssue, ...]:
    if normalize_for_compare(expected) == normalize_for_compare(transcript):
        return ()

    expected_normalized, expected_offsets = _normalize_with_offsets(expected)
    transcript_normalized = normalize_for_compare(transcript)
    issues: list[PronunciationIssue] = []
    seen_spans: set[tuple[int, int]] = set()
    matcher = SequenceMatcher(
        a=expected_normalized,
        b=transcript_normalized,
        autojunk=False,
    )
    for (
        tag,
        expected_start,
        expected_end,
        transcript_start,
        transcript_end,
    ) in matcher.get_opcodes():
        if tag == "equal":
            continue
        if expected_start == expected_end:
            continue
        original_start = expected_offsets[expected_start][0]
        original_end = expected_offsets[expected_end - 1][1]
        for token in _kanji_tokens_overlapping(expected, original_start, original_end):
            span = (token.start, token.end)
            if span in seen_spans:
                continue
            transcript_fragment = transcript[transcript_start:transcript_end]
            suggested = overrides.get(token.surface) or _token_reading(token.surface)
            if not suggested or suggested == token.surface:
                continue
            issues.append(
                PronunciationIssue(
                    expected_fragment=token.surface,
                    transcript_fragment=transcript_fragment,
                    suggested_fragment=suggested,
                    reason="kanji_mismatch",
                    expected_start=token.start,
                    expected_end=token.end,
                ),
            )
            seen_spans.add(span)
    return tuple(issues)


def rewrite_with_detected_issues(
    text: str,
    issues: tuple[PronunciationIssue, ...],
) -> str:
    if all(
        issue.expected_start is not None and issue.expected_end is not None
        for issue in issues
    ):
        output = text
        for issue in sorted(
            issues,
            key=lambda item: item.expected_start or 0,
            reverse=True,
        ):
            if not issue.suggested_fragment:
                continue
            start = issue.expected_start
            end = issue.expected_end
            if start is None or end is None:
                continue
            output = f"{output[:start]}{issue.suggested_fragment}{output[end:]}"
        return output

    output = text
    for issue in issues:
        if issue.suggested_fragment:
            output = output.replace(issue.expected_fragment, issue.suggested_fragment)
    return output


def text_to_hiragana_reading(text: str) -> str:
    return "".join(_token_reading(token.surface) for token in _tokens_with_spans(text))


@dataclass(frozen=True, slots=True)
class _TokenSpan:
    surface: str
    start: int
    end: int


def _normalize_with_offsets(text: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    output: list[str] = []
    offsets: list[tuple[int, int]] = []
    for index, character in enumerate(text):
        normalized = normalize_for_compare(character)
        for normalized_character in normalized:
            output.append(normalized_character)
            offsets.append((index, index + 1))
    return "".join(output), tuple(offsets)


def _kanji_tokens_overlapping(
    text: str,
    start: int,
    end: int,
) -> tuple[_TokenSpan, ...]:
    return tuple(
        token
        for token in _tokens_with_spans(text)
        if token.start < end and start < token.end and contains_kanji(token.surface)
    )


def _tokens_with_spans(text: str) -> tuple[_TokenSpan, ...]:
    tokens: list[_TokenSpan] = []
    cursor = 0
    for token in _tagger()(text):
        surface = token.surface
        if not surface:
            continue
        start = text.find(surface, cursor)
        if start < 0:
            start = cursor
        end = start + len(surface)
        tokens.append(_TokenSpan(surface=surface, start=start, end=end))
        cursor = end
    return tuple(tokens)


def _token_reading(surface: str) -> str:
    readings: list[str] = []
    for token in _tagger()(surface):
        reading = getattr(token.feature, "pron", None)
        if not reading or reading == "*":
            reading = getattr(token.feature, "kana", None)
        readings.append(_katakana_to_hiragana(reading or token.surface))
    return "".join(readings)


def _katakana_to_hiragana(text: str) -> str:
    return "".join(
        chr(ord(character) - 0x60) if "ァ" <= character <= "ヶ" else character
        for character in text
    )


@lru_cache(maxsize=1)
def _tagger() -> Any:
    import fugashi  # noqa: PLC0415  # lazy: MeCab is only needed for corrections

    return fugashi.Tagger()
