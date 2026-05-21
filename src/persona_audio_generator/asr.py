"""ASR adapters used for transcript-based quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

try:
    import whisper
except ImportError:
    whisper = None

if TYPE_CHECKING:
    from pathlib import Path

    from persona_audio_generator.config import ASRConfig
    from persona_audio_generator.tts import AudioArtifact


@dataclass(frozen=True, slots=True)
class Transcription:
    chunk_id: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return {"chunk_id": self.chunk_id, "text": self.text}


class Transcriber(Protocol):
    def transcribe_artifacts(
        self,
        artifacts: tuple[AudioArtifact, ...],
    ) -> tuple[Transcription, ...]: ...

    def transcribe_path(self, audio_path: Path) -> str: ...


class DryRunTranscriber:
    """Echoes the synthesis text, so quality checks always pass in dry-run."""

    def transcribe_artifacts(
        self,
        artifacts: tuple[AudioArtifact, ...],
    ) -> tuple[Transcription, ...]:
        return tuple(
            Transcription(chunk_id=artifact.chunk_id, text=artifact.synthesis_text)
            for artifact in artifacts
        )

    def transcribe_path(self, audio_path: Path) -> str:  # noqa: ARG002
        return ""


class WhisperTranscriber:
    def __init__(self, config: ASRConfig) -> None:
        self.config = config
        self._model: Any | None = None

    def transcribe_artifacts(
        self,
        artifacts: tuple[AudioArtifact, ...],
    ) -> tuple[Transcription, ...]:
        return tuple(
            Transcription(
                chunk_id=artifact.chunk_id,
                text=self.transcribe_path(artifact.audio_path),
            )
            for artifact in artifacts
        )

    def transcribe_path(self, audio_path: Path) -> str:
        result = self._load_model().transcribe(
            str(audio_path),
            language=self.config.language_code,
            fp16=False,
        )
        return str(result.get("text", "")).strip()

    def _load_model(self) -> Any:
        if self._model is None:
            if whisper is None:
                msg = "Whisper ASR requires openai-whisper to be installed."
                raise RuntimeError(msg)
            self._model = whisper.load_model(
                self.config.model,
                device=self.config.device,
            )
        return self._model
