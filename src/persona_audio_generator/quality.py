"""Objective quality checks for generated reading transcripts."""

from __future__ import annotations

from difflib import SequenceMatcher

from persona_audio_generator.pronunciation import (
    KANJI_PATTERN,
    apply_pronunciation_overrides,
    normalize_for_compare,
)

# Whisper often writes counters/times as digits while the script spells them
# out; treat these as equivalent so they do not inflate the error rate.
NUMERIC_EQUIVALENTS = (
    ("一泊", "1泊"),
    ("二泊", "2泊"),
    ("三泊", "3泊"),
    ("一階", "1階"),
    ("二階", "2階"),
    ("三階", "3階"),
    ("一時", "1時"),
    ("二時", "2時"),
    ("三時", "3時"),
    ("四時", "4時"),
    ("五時", "5時"),
    ("六時", "6時"),
    ("七時", "7時"),
    ("八時", "8時"),
    ("九時", "9時"),
    ("十時", "10時"),
)


def kanji_error_rate(expected: str, actual: str) -> float:
    """Fraction of the expected kanji not preserved in the ASR transcript.

    The two strings are aligned and each expected kanji is checked for whether it
    falls inside a matched block (i.e. the same kanji appears, aligned, in the
    transcript). This judges whether the audio conveyed the intended kanji, which
    is a far cleaner misread signal than character CER once readings are rewritten
    to kana (kana synthesis text vs kanji transcript would otherwise inflate CER).
    """
    kanji_positions = [
        index for index, char in enumerate(expected) if KANJI_PATTERN.match(char)
    ]
    if not kanji_positions:
        return 0.0
    matcher = SequenceMatcher(a=expected, b=actual, autojunk=False)
    matched: set[int] = set()
    for block in matcher.get_matching_blocks():
        matched.update(range(block.a, block.a + block.size))
    missed = sum(1 for index in kanji_positions if index not in matched)
    return missed / len(kanji_positions)


def character_error_rate(
    expected: str,
    actual: str,
    pronunciation_overrides: dict[str, str] | None = None,
) -> float:
    normalized_expected = normalize_for_quality(
        expected,
        pronunciation_overrides=pronunciation_overrides,
    )
    normalized_actual = normalize_for_quality(
        actual,
        pronunciation_overrides=pronunciation_overrides,
    )
    if not normalized_expected:
        return 0.0 if not normalized_actual else 1.0
    return levenshtein_distance(normalized_expected, normalized_actual) / len(
        normalized_expected,
    )


def normalize_for_quality(
    text: str,
    pronunciation_overrides: dict[str, str] | None = None,
) -> str:
    rewritten = apply_pronunciation_overrides(text, pronunciation_overrides or {})
    normalized = normalize_for_compare(rewritten)
    for source, target in NUMERIC_EQUIVALENTS:
        normalized = normalized.replace(source, target)
    return normalized


def levenshtein_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous_row = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current_row = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            insertion_cost = current_row[right_index - 1] + 1
            deletion_cost = previous_row[right_index] + 1
            substitution_cost = previous_row[right_index - 1] + (
                left_char != right_char
            )
            current_row.append(
                min(insertion_cost, deletion_cost, substitution_cost),
            )
        previous_row = current_row
    return previous_row[-1]
