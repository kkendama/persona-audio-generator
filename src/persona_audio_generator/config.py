"""Configuration loading for reading-synthesis runs."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from persona_audio_generator.chunking import ChunkingConfig
from persona_audio_generator.models import VoiceSpec
from persona_audio_generator.persona_voice import PersonaVoiceConfig

DEFAULT_CONFIG_PATH = Path("configs/default.toml")


@dataclass(frozen=True, slots=True)
class TTSConfig:
    # Engine used to synthesize the one-shot reference clip before it is frozen
    # and cloned by Base: "voice_design" (design a voice from a description) or
    # "custom_voice" (pick a named CustomVoice speaker).
    reference_engine: str = "voice_design"
    voice_design_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    custom_voice_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    base_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    tokenizer_model: str = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
    language: str = "Japanese"
    device_map: str = "cuda:0"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    max_new_tokens: int = 2048
    # Chunks cloned per batched generate call. Set <= 0 to batch a whole document.
    batch_size: int = 8

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> Self:
        return cls(
            reference_engine=str(payload.get("reference_engine", "voice_design")),
            voice_design_model=str(
                payload.get(
                    "voice_design_model",
                    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                ),
            ),
            custom_voice_model=str(
                payload.get(
                    "custom_voice_model",
                    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                ),
            ),
            base_model=str(
                payload.get("base_model", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
            ),
            tokenizer_model=str(
                payload.get("tokenizer_model", "Qwen/Qwen3-TTS-Tokenizer-12Hz"),
            ),
            language=str(payload.get("language", "Japanese")),
            device_map=str(payload.get("device_map", "cuda:0")),
            dtype=str(payload.get("dtype", "bfloat16")),
            attn_implementation=str(payload.get("attn_implementation", "sdpa")),
            max_new_tokens=int(payload.get("max_new_tokens", 2048)),
            batch_size=int(payload.get("batch_size", 8)),
        )


@dataclass(frozen=True, slots=True)
class ASRConfig:
    model: str = "large-v3"
    language_code: str = "ja"
    device: str | None = None

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> Self:
        return cls(
            model=str(payload.get("model", "large-v3")),
            language_code=str(payload.get("language_code", "ja")),
            device=_optional_str(payload.get("device")),
        )


@dataclass(frozen=True, slots=True)
class QualityConfig:
    # Pass/fail gate: fraction of expected kanji the ASR must preserve.
    max_kanji_error_rate: float = 0.1
    # Informational only (kana-substituted synthesis text inflates plain CER).
    max_character_error_rate: float = 0.08
    max_regeneration_attempts: int = 1

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> Self:
        return cls(
            max_kanji_error_rate=float(
                payload.get("max_kanji_error_rate", 0.1),
            ),
            max_character_error_rate=float(
                payload.get("max_character_error_rate", 0.08),
            ),
            max_regeneration_attempts=int(
                payload.get("max_regeneration_attempts", 1),
            ),
        )


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    tts: TTSConfig
    asr: ASRConfig
    quality: QualityConfig
    chunking: ChunkingConfig
    voices: tuple[VoiceSpec, ...]
    pronunciation_overrides: dict[str, str] = field(default_factory=dict)
    persona_voice: PersonaVoiceConfig = field(default_factory=PersonaVoiceConfig)
    join_silence_seconds: float = 0.3
    reference_max_chars: int = 60

    def voice(self, voice_id: str | None = None) -> VoiceSpec:
        if voice_id is None:
            if not self.voices:
                msg = "no voices configured"
                raise ValueError(msg)
            return self.voices[0]
        for candidate in self.voices:
            if candidate.voice_id == voice_id:
                return candidate
        msg = f"unknown voice: {voice_id}"
        raise ValueError(msg)


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> PipelineConfig:
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    voices_payload = payload.get("voices", ())
    if not isinstance(voices_payload, list):
        msg = "voices must be a list of tables"
        raise TypeError(msg)
    overrides = payload.get("pronunciation_overrides", {})
    if not isinstance(overrides, dict):
        msg = "pronunciation_overrides must be a table"
        raise TypeError(msg)
    chunking_table = _table(payload, "chunking")
    return PipelineConfig(
        tts=TTSConfig.from_mapping(_table(payload, "tts")),
        asr=ASRConfig.from_mapping(_table(payload, "asr")),
        quality=QualityConfig.from_mapping(_table(payload, "quality")),
        chunking=ChunkingConfig.from_mapping(chunking_table),
        voices=tuple(VoiceSpec.from_mapping(item) for item in voices_payload),
        pronunciation_overrides={
            str(key): str(value) for key, value in overrides.items()
        },
        persona_voice=PersonaVoiceConfig.from_mapping(_table(payload, "persona_voice")),
        join_silence_seconds=float(chunking_table.get("join_silence_seconds", 0.3)),
        reference_max_chars=int(chunking_table.get("reference_max_chars", 60)),
    )


def _table(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key, {})
    if not isinstance(value, dict):
        msg = f"{key} must be a table"
        raise TypeError(msg)
    return value


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)
