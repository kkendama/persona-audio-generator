"""Tests for pronunciation detection and rewriting."""

from __future__ import annotations

import pytest

from persona_audio_generator.pronunciation import (
    apply_pronunciation_overrides,
    contains_kanji,
    detect_pronunciation_issues,
    normalize_for_compare,
    rewrite_with_detected_issues,
)
from persona_audio_generator.quality import character_error_rate, kanji_error_rate


def test_contains_kanji():
    assert contains_kanji("日本橋")
    assert not contains_kanji("ひらがな")


def test_normalize_strips_punctuation():
    assert normalize_for_compare("こんにちは、世界。") == normalize_for_compare(
        "こんにちは世界",
    )


def test_overrides_applied_longest_first():
    text = "日本橋の市場へ。"
    result = apply_pronunciation_overrides(
        text,
        {"日本橋": "にほんばし", "市場": "しじょう"},
    )
    assert result == "にほんばしのしじょうへ。"


def test_identical_text_has_zero_cer():
    assert character_error_rate("日本橋", "日本橋") == 0.0


def test_kanji_error_rate_zero_when_kanji_preserved():
    assert kanji_error_rate("日本橋を渡る。", "日本橋を渡る。") == 0.0


def test_kanji_error_rate_high_when_kanji_missing():
    # The kanji compound was dropped/misheard by ASR.
    assert kanji_error_rate("日本橋を渡る。", "を渡る。") >= 0.5


def test_kanji_error_rate_zero_for_kana_only_text():
    assert kanji_error_rate("ひらがなだけ", "まったく違う") == 0.0


def test_misread_kanji_detected_and_rewritten():
    pytest.importorskip("fugashi")
    expected = "日本橋を渡る。"
    transcript = "を渡る"  # the kanji compound was dropped by ASR
    issues = detect_pronunciation_issues(
        expected,
        transcript,
        overrides={"日本橋": "にほんばし"},
    )
    assert issues
    rewritten = rewrite_with_detected_issues(expected, issues)
    assert "日本橋" not in rewritten
    assert "にほんばし" in rewritten


def test_no_issue_when_transcript_matches():
    pytest.importorskip("fugashi")
    issues = detect_pronunciation_issues("日本橋", "日本橋", overrides={})
    assert issues == ()
