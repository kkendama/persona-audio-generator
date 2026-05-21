"""Reading-speech synthesis with a single frozen voice per document.

A short reference clip is generated once (CustomVoice) or supplied, then frozen
into a voice-clone prompt that every chunk reuses (Base). Freezing the reference
to disk keeps the timbre identical across chunks and across regeneration
attempts, and makes runs resumable.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

try:
    import soundfile as sf
except ImportError:
    sf = None

if TYPE_CHECKING:
    from collections.abc import Iterator

    from persona_audio_generator.config import TTSConfig
    from persona_audio_generator.models import Chunk, VoiceSpec


@dataclass(frozen=True, slots=True)
class AudioArtifact:
    chunk_id: str
    text: str
    synthesis_text: str
    audio_path: Path
    sample_rate: int | None = None
    num_frames: int | None = None

    @property
    def duration(self) -> float | None:
        if self.sample_rate and self.num_frames:
            return self.num_frames / self.sample_rate
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "synthesis_text": self.synthesis_text,
            "audio_path": str(self.audio_path),
            "sample_rate": self.sample_rate,
            "num_frames": self.num_frames,
            "duration": self.duration,
        }


def _batched(
    items: tuple[Chunk, ...],
    size: int,
) -> Iterator[tuple[Chunk, ...]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _effective_batch_size(total: int, configured: int) -> int:
    if configured <= 0:
        return max(1, total)
    return min(total, configured)


class ReadingSynthesizer(Protocol):
    def prepare_reference(self, voice: VoiceSpec) -> Path | None: ...

    def reset_reference(self, voice: VoiceSpec) -> None: ...

    def synthesize(
        self,
        voice: VoiceSpec,
        chunks: tuple[Chunk, ...],
        output_dir: Path,
    ) -> tuple[AudioArtifact, ...]: ...


class DryRunReadingSynthesizer:
    """Writes per-chunk text artifacts instead of generating audio."""

    def prepare_reference(self, voice: VoiceSpec) -> Path | None:  # noqa: ARG002
        return None

    def reset_reference(self, voice: VoiceSpec) -> None:
        """No reference clip exists in dry-run."""

    def synthesize(
        self,
        voice: VoiceSpec,
        chunks: tuple[Chunk, ...],
        output_dir: Path,
    ) -> tuple[AudioArtifact, ...]:
        output_dir.mkdir(parents=True, exist_ok=True)
        artifacts: list[AudioArtifact] = []
        for chunk in chunks:
            artifact_path = output_dir / f"{chunk.chunk_id}_{voice.voice_id}.txt"
            artifact_path.write_text(
                f"{chunk.text_for_synthesis}\n",
                encoding="utf-8",
            )
            artifacts.append(
                AudioArtifact(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    synthesis_text=chunk.text_for_synthesis,
                    audio_path=artifact_path,
                ),
            )
        return tuple(artifacts)


class QwenReadingSynthesizer:
    """Qwen3-TTS CustomVoice reference plus Base voice-clone synthesis."""

    def __init__(self, config: TTSConfig, references_dir: Path) -> None:
        self.config = config
        self.references_dir = references_dir
        self._voice_design_model: Any | None = None
        self._custom_voice_model: Any | None = None
        self._base_model: Any | None = None
        self._clone_prompts: dict[str, Any] = {}

    def synthesize(
        self,
        voice: VoiceSpec,
        chunks: tuple[Chunk, ...],
        output_dir: Path,
    ) -> tuple[AudioArtifact, ...]:
        if sf is None:
            msg = "Qwen synthesis requires soundfile to be installed."
            raise RuntimeError(msg)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.prepare_reference(voice)
        prompt = self._clone_prompts[voice.voice_id]
        language = voice.language or self.config.language
        artifacts: list[AudioArtifact] = []
        batch_size = _effective_batch_size(len(chunks), self.config.batch_size)
        for batch in _batched(chunks, batch_size):
            # Qwen3-TTS broadcasts a single reusable prompt across the text
            # list, so one document can be cloned in one or a few batched calls.
            wavs, sample_rate = self._base().generate_voice_clone(
                text=[chunk.text_for_synthesis for chunk in batch],
                language=[language] * len(batch),
                voice_clone_prompt=prompt,
                max_new_tokens=self.config.max_new_tokens,
            )
            for chunk, audio in zip(batch, wavs, strict=True):
                artifact_path = output_dir / f"{chunk.chunk_id}_{voice.voice_id}.wav"
                sf.write(artifact_path, audio, sample_rate)
                artifacts.append(
                    AudioArtifact(
                        chunk_id=chunk.chunk_id,
                        text=chunk.text,
                        synthesis_text=chunk.text_for_synthesis,
                        audio_path=artifact_path,
                        sample_rate=int(sample_rate),
                        num_frames=len(audio),
                    ),
                )
        return tuple(artifacts)

    def prepare_reference(self, voice: VoiceSpec) -> Path | None:
        reference_audio, reference_text = self._reference(voice)
        if voice.voice_id not in self._clone_prompts:
            self._clone_prompts[voice.voice_id] = (
                self._base().create_voice_clone_prompt(
                    ref_audio=reference_audio,
                    ref_text=reference_text,
                    x_vector_only_mode=False,
                )
            )
        return Path(reference_audio)

    def reset_reference(self, voice: VoiceSpec) -> None:
        """Drop the frozen reference so the next prepare regenerates it."""
        self._clone_prompts.pop(voice.voice_id, None)
        if voice.reference_audio:
            return
        frozen = self.references_dir / f"{voice.voice_id}_reference.wav"
        if frozen.exists():
            frozen.unlink()

    def _reference(self, voice: VoiceSpec) -> tuple[str, str]:
        if sf is None:
            msg = "Qwen synthesis requires soundfile to be installed."
            raise RuntimeError(msg)
        reference_text = voice.seed_text
        if not reference_text:
            msg = f"voice {voice.voice_id} needs seed_text to build a reference"
            raise ValueError(msg)
        if voice.reference_audio:
            return voice.reference_audio, reference_text

        self.references_dir.mkdir(parents=True, exist_ok=True)
        reference_path = self.references_dir / f"{voice.voice_id}_reference.wav"
        if reference_path.exists():
            return str(reference_path), reference_text

        wavs, sample_rate = self._generate_reference(voice, reference_text)
        sf.write(reference_path, wavs[0], sample_rate)
        return str(reference_path), reference_text

    def _generate_reference(
        self,
        voice: VoiceSpec,
        reference_text: str,
    ) -> tuple[list[Any], int]:
        language = voice.language or self.config.language
        if self.config.reference_engine == "voice_design":
            return self._voice_design().generate_voice_design(
                text=reference_text,
                instruct=voice.instruct,
                language=language,
                max_new_tokens=self.config.max_new_tokens,
            )
        return self._custom_voice().generate_custom_voice(
            text=reference_text,
            language=language,
            speaker=voice.speaker,
            instruct=voice.instruct,
            max_new_tokens=self.config.max_new_tokens,
        )

    def _voice_design(self) -> Any:
        if self._voice_design_model is None:
            self._voice_design_model = self._load_model(self.config.voice_design_model)
        return self._voice_design_model

    def _custom_voice(self) -> Any:
        if self._custom_voice_model is None:
            self._custom_voice_model = self._load_model(self.config.custom_voice_model)
        return self._custom_voice_model

    def _base(self) -> Any:
        if self._base_model is None:
            self._base_model = self._load_model(self.config.base_model)
        return self._base_model

    def _load_model(self, model_id: str) -> Any:
        try:
            torch = importlib.import_module("torch")
            qwen_tts = importlib.import_module("qwen_tts")
        except ImportError as exc:
            msg = (
                "Qwen synthesis requires qwen-tts, torch, and soundfile. "
                "Install the GPU extra in a CUDA environment (uv sync --extra gpu)."
            )
            raise RuntimeError(msg) from exc

        dtype = getattr(torch, self.config.dtype)
        return qwen_tts.Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=self.config.device_map,
            dtype=dtype,
            attn_implementation=self.config.attn_implementation,
        )
