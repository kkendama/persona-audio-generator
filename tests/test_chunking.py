"""Tests for long-form text chunking."""

from __future__ import annotations

from persona_audio_generator.chunking import (
    ChunkingConfig,
    chunk_document,
    opening_text,
    strip_leading_gloss,
)
from persona_audio_generator.models import Document


def _doc(text: str) -> Document:
    return Document(doc_id="d", title="t", text=text)


def test_packs_sentences_toward_target_without_exceeding_max():
    config = ChunkingConfig(target_chars=20, max_chars=30, min_chars=1)
    text = "あいうえお。" * 10
    chunks = chunk_document(_doc(text), config)
    assert chunks
    assert all(len(chunk.text) <= config.max_chars for chunk in chunks)
    assert all(chunk.text.endswith("。") for chunk in chunks)


def test_sentence_terminator_keeps_closing_quote():
    config = ChunkingConfig(target_chars=80, max_chars=100, min_chars=1)
    chunks = chunk_document(_doc("「おはよう。」と言った。"), config)
    joined = "".join(chunk.text for chunk in chunks)
    assert "」" in chunks[0].text
    assert joined == "「おはよう。」と言った。"


def test_oversize_sentence_is_split_under_max():
    config = ChunkingConfig(target_chars=10, max_chars=12, min_chars=1)
    # A single sentence longer than max_chars, with soft breaks.
    text = "これは、とても、とても、長い、一つの、文です。"
    chunks = chunk_document(_doc(text), config)
    assert all(len(chunk.text) <= config.max_chars for chunk in chunks)


def test_hard_split_when_no_soft_breaks():
    config = ChunkingConfig(target_chars=5, max_chars=5, min_chars=1)
    text = "あ" * 23
    chunks = chunk_document(_doc(text), config)
    assert all(len(chunk.text) <= 5 for chunk in chunks)
    assert "".join(chunk.text for chunk in chunks) == text


def test_short_chunk_is_merged_forward():
    config = ChunkingConfig(target_chars=40, max_chars=60, min_chars=10)
    chunks = chunk_document(
        _doc("はい。今日はとても良い天気で散歩日和ですね。"), config
    )
    assert all(len(chunk.text) >= config.min_chars for chunk in chunks[:-1])


def test_newline_acts_as_sentence_boundary():
    config = ChunkingConfig(target_chars=4, max_chars=5, min_chars=1)
    chunks = chunk_document(_doc("第一段落\n第二段落"), config)
    texts = [chunk.text for chunk in chunks]
    assert "第一段落" in texts
    assert "第二段落" in texts


def test_char_offsets_point_into_source():
    config = ChunkingConfig(target_chars=80, max_chars=100, min_chars=1)
    text = "  最初の文。\n二番目の文。"
    doc = _doc(text)
    chunks = chunk_document(doc, config)
    for chunk in chunks:
        assert text[chunk.start_char : chunk.end_char].strip() != ""


def test_strip_leading_gloss_removes_title_reading():
    assert (
        strip_leading_gloss("国の一覧（くにのいちらん）は、世界の独立国の一覧。")
        == "国の一覧は、世界の独立国の一覧。"
    )


def test_strip_leading_gloss_handles_nested_parentheses():
    text = "日渡 早紀（ひわたり さき、1961年（昭和36年）7月5日 - ）は漫画家。"
    assert strip_leading_gloss(text) == "日渡 早紀は漫画家。"


def test_strip_leading_gloss_keeps_mid_sentence_parentheses():
    # The clause break before the paren means it is not a title gloss.
    text = "FAQとは、よくある（あると想定される）質問のこと。"
    assert strip_leading_gloss(text) == text


def test_strip_leading_gloss_noop_without_leading_paren():
    assert strip_leading_gloss("普通の文章です。") == "普通の文章です。"


def test_opening_text_is_bounded():
    text = "短い文。" + "長い文がここに続きます。" * 5
    opening = opening_text(_doc(text), max_chars=20)
    assert len(opening) <= 20
    assert opening.startswith("短い文。")
