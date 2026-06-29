"""Contrato dos backends de ASR (reconhecimento de fala)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from babel.core.types import AudioChunk, Transcript


class ASRBackend(ABC):
    """Converte áudio em texto.

    Implementações: faster-whisper (padrão), whisper.cpp, etc.

    O ciclo de vida é load() -> transcribe()* -> unload(). O gerenciador de
    VRAM pode chamar unload() para liberar memória quando o estágio fica ocioso.
    """

    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        """Carrega o modelo na VRAM. Idempotente."""

    @abstractmethod
    def unload(self) -> None:
        """Libera a VRAM. Idempotente."""

    @abstractmethod
    def transcribe(self, audio: AudioChunk, lang: Optional[str] = None) -> Transcript:
        """Transcreve um bloco de áudio.

        Args:
            audio: bloco mono float32 segmentado por VAD.
            lang: força o idioma de origem (ISO); None = detecção automática.
        """

    @property
    def is_loaded(self) -> bool:
        return getattr(self, "_loaded", False)
