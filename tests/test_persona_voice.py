"""Tests for persona-to-voice (VoiceDesign) mapping."""

from __future__ import annotations

from persona_audio_generator.models import Persona
from persona_audio_generator.persona_voice import PersonaVoiceConfig, resolve_voice


def _config() -> PersonaVoiceConfig:
    return PersonaVoiceConfig()


def test_structured_facts_are_prepended_to_persona_summary():
    summary = "地域支援に熱心で、利用者との対話を大切にしている。"
    voice = resolve_voice(
        Persona(
            persona_id="x",
            sex="女",
            age=72,
            occupation="介護福祉業 中堅",
            description=summary,
        ),
        _config(),
    )
    assert voice.instruct == f"72歳の女性。介護福祉業 中堅。{summary}"


def test_description_not_duplicated_when_it_already_starts_with_facts():
    summary = "72歳の女性。介護福祉業 中堅。地域支援に熱心。"
    voice = resolve_voice(
        Persona(
            persona_id="x",
            sex="女",
            age=72,
            occupation="介護福祉業 中堅",
            description=summary,
        ),
        _config(),
    )
    assert voice.instruct == summary


def test_fallback_to_factual_fields_when_no_summary():
    voice = resolve_voice(
        Persona(persona_id="x", sex="男", age=34, occupation="ソフトウェア開発"),
        _config(),
    )
    assert "34歳" in voice.instruct
    assert "男性" in voice.instruct
    assert "ソフトウェア開発" in voice.instruct


def test_voice_design_uses_no_named_speaker():
    voice = resolve_voice(
        Persona(persona_id="x", sex="女", age=50, description="説明文。"),
        _config(),
    )
    assert voice.speaker == ""
    assert voice.seed_text == ""
    assert voice.voice_id == "x"


def test_persona_from_mapping_parses_nemotron_fields():
    persona = Persona.from_mapping(
        {
            "uuid": "u1",
            "sex": "女",
            "age": 72,
            "region": "関東地方",
            "prefecture": "東京都",
            "occupation": "介護福祉業 中堅",
            "persona": "説明文",
        },
    )
    assert persona.persona_id == "u1"
    assert persona.age == 72
    assert persona.description == "説明文"
