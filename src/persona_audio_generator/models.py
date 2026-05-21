"""Core data models for long-form reading synthesis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_LANGUAGE = "Japanese"


@dataclass(frozen=True, slots=True)
class Persona:
    """A speaker persona, typically derived from Nemotron-Personas-Japan."""

    persona_id: str
    sex: str = ""
    age: int | None = None
    region: str = ""
    prefecture: str = ""
    occupation: str = ""
    description: str = ""

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> Self:
        age_value = payload.get("age")
        return cls(
            persona_id=str(payload.get("uuid") or payload["id"]),
            sex=str(payload.get("sex", "")),
            age=int(age_value)
            if isinstance(age_value, (int, str)) and str(age_value).isdigit()
            else None,
            region=str(payload.get("region", "")),
            prefecture=str(payload.get("prefecture", "")),
            occupation=str(payload.get("occupation", "")),
            description=str(payload.get("persona", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "sex": self.sex,
            "age": self.age,
            "region": self.region,
            "prefecture": self.prefecture,
            "occupation": self.occupation,
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class VoiceSpec:
    """A resolved voice used to synthesize a whole document consistently."""

    voice_id: str
    speaker: str = ""
    instruct: str = ""
    seed_text: str = ""
    language: str = DEFAULT_LANGUAGE
    reference_audio: str | None = None
    display_name: str = ""

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> Self:
        voice_id = str(payload["id"])
        return cls(
            voice_id=voice_id,
            speaker=str(payload.get("speaker", "")),
            instruct=str(payload.get("instruct", "")),
            seed_text=str(payload.get("seed_text", "")),
            language=str(payload.get("language", DEFAULT_LANGUAGE)),
            reference_audio=_optional_str(payload.get("reference_audio")),
            display_name=str(payload.get("display_name", voice_id)),
        )

    def with_seed_text(self, seed_text: str) -> Self:
        return type(self)(
            voice_id=self.voice_id,
            speaker=self.speaker,
            instruct=self.instruct,
            seed_text=seed_text,
            language=self.language,
            reference_audio=self.reference_audio,
            display_name=self.display_name,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.voice_id,
            "display_name": self.display_name,
            "speaker": self.speaker,
            "instruct": self.instruct,
            "seed_text": self.seed_text,
            "language": self.language,
            "reference_audio": self.reference_audio,
        }


@dataclass(frozen=True, slots=True)
class Document:
    """A source long-form text to be read aloud."""

    doc_id: str
    title: str
    text: str
    source: str = ""
    language: str = DEFAULT_LANGUAGE
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "source": self.source,
            "language": self.language,
            "metadata": self.metadata,
        }


@dataclass(frozen=True, slots=True)
class Chunk:
    """A unit of text synthesized as one audio segment.

    ``text`` is the ground-truth transcript (kanji preserved); ``synthesis_text``
    holds an optional pronunciation-corrected variant (e.g. misread kanji
    rewritten as hiragana) that is fed to the TTS model instead.
    """

    chunk_id: str
    text: str
    synthesis_text: str | None = None
    start_char: int = 0
    end_char: int = 0

    @property
    def text_for_synthesis(self) -> str:
        return self.synthesis_text or self.text

    def with_synthesis_text(self, synthesis_text: str) -> Self:
        return type(self)(
            chunk_id=self.chunk_id,
            text=self.text,
            synthesis_text=synthesis_text,
            start_char=self.start_char,
            end_char=self.end_char,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "synthesis_text": self.synthesis_text,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }


@dataclass(frozen=True, slots=True)
class Segment:
    """A synthesized audio segment paired with its transcript and timing."""

    segment_id: str
    text: str
    synthesis_text: str
    audio_path: Path
    sample_rate: int | None = None
    duration: float | None = None
    start: float | None = None
    end: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "text": self.text,
            "synthesis_text": self.synthesis_text,
            "audio_path": str(self.audio_path),
            "sample_rate": self.sample_rate,
            "duration": self.duration,
            "start": self.start,
            "end": self.end,
        }


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)
