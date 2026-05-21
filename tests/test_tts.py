"""Tests for Qwen synthesizer batching behavior."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from persona_audio_generator.config import TTSConfig
from persona_audio_generator.models import Chunk, VoiceSpec
from persona_audio_generator.tts import QwenReadingSynthesizer

if TYPE_CHECKING:
    from pathlib import Path


class _FakeBaseModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate_voice_clone(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
        self.calls.append(kwargs)
        return (
            [np.zeros(4, dtype=np.float32) for _ in kwargs["text"]],
            24_000,
        )


class _FakeQwenReadingSynthesizer(QwenReadingSynthesizer):
    def __init__(self, config: TTSConfig, references_dir: Path) -> None:
        super().__init__(config, references_dir)
        self.fake_base = _FakeBaseModel()
        self.prompt = [object()]

    def prepare_reference(self, voice: VoiceSpec) -> Path | None:
        self._clone_prompts[voice.voice_id] = self.prompt
        return None

    def _base(self) -> _FakeBaseModel:
        return self.fake_base


def _chunks() -> tuple[Chunk, ...]:
    return (
        Chunk(chunk_id="c1", text="最初の文。"),
        Chunk(chunk_id="c2", text="次の文。"),
    )


def test_qwen_synthesizer_batches_whole_document_when_batch_size_is_zero(
    tmp_path: Path,
) -> None:
    synthesizer = _FakeQwenReadingSynthesizer(
        TTSConfig(batch_size=0),
        tmp_path / "references",
    )

    synthesizer.synthesize(
        VoiceSpec(voice_id="v"),
        _chunks(),
        tmp_path / "segments",
    )

    assert len(synthesizer.fake_base.calls) == 1
    call = synthesizer.fake_base.calls[0]
    assert call["text"] == ["最初の文。", "次の文。"]
    assert call["voice_clone_prompt"] is synthesizer.prompt


def test_qwen_synthesizer_respects_positive_batch_size(tmp_path: Path) -> None:
    synthesizer = _FakeQwenReadingSynthesizer(
        TTSConfig(batch_size=1),
        tmp_path / "references",
    )

    synthesizer.synthesize(
        VoiceSpec(voice_id="v"),
        _chunks(),
        tmp_path / "segments",
    )

    assert [call["text"] for call in synthesizer.fake_base.calls] == [
        ["最初の文。"],
        ["次の文。"],
    ]
