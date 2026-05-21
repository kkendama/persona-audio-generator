"""Map Nemotron-Personas-Japan personas to Qwen3-TTS VoiceDesign voices.

VoiceDesign synthesizes a voice from a natural-language description rather than a
fixed speaker. Structured persona fields (age, sex, occupation) are prepended to
the free-form ``persona`` summary so VoiceDesign receives the facts most likely
to affect the reference voice even when the summary omits them. No timbre/pace
adjectives are invented. ``seed_text`` is left empty so the pipeline bootstraps
the reference clip from the document opening.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from persona_audio_generator.models import Persona, VoiceSpec

FEMALE_TOKENS = frozenset({"女", "女性", "female", "f", "woman"})
MALE_TOKENS = frozenset({"男", "男性", "male", "m", "man"})


@dataclass(frozen=True, slots=True)
class PersonaVoiceConfig:
    language: str = "Japanese"

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> PersonaVoiceConfig:
        return cls(language=str(payload.get("language", "Japanese")))


def resolve_voice(persona: Persona, config: PersonaVoiceConfig) -> VoiceSpec:
    return VoiceSpec(
        voice_id=persona.persona_id,
        speaker="",
        instruct=_instruct(persona),
        seed_text="",
        language=config.language,
        display_name=_display_name(persona),
    )


def _instruct(persona: Persona) -> str:
    """Prepend structured facts, then keep the persona summary intact."""
    facts = _structured_facts(persona)
    description = persona.description.strip()
    if facts and description:
        if description.startswith(facts):
            return description
        return f"{facts}{description}"
    return description or facts or "落ち着いた語り口で丁寧に朗読する。"


def _structured_facts(persona: Persona) -> str:
    gender = _gender_word(persona.sex)
    age = f"{persona.age}歳" if persona.age else ""
    head = f"{age}の{gender}" if age and gender else (age or gender)
    parts = [part for part in (head, persona.occupation) if part]
    return "。".join(parts) + "。" if parts else ""


def _gender_word(sex: str) -> str:
    token = sex.strip().casefold()
    if token in FEMALE_TOKENS:
        return "女性"
    if token in MALE_TOKENS:
        return "男性"
    return ""


def _display_name(persona: Persona) -> str:
    parts = [persona.sex, str(persona.age) if persona.age else "", persona.occupation]
    label = "/".join(part for part in parts if part)
    return label or persona.persona_id
