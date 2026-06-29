"""Contrato dos backends de TTS (síntese de voz + clonagem)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator, Optional

from babel.core.types import SpeechChunk, Translation


class TTSBackend(ABC):
    """Sintetiza fala natural, opcionalmente clonando uma voz de referência.

    Implementação padrão: XTTS-v2 (clonagem zero-shot a partir de ~6s de áudio).

    Suporta dois modos de saída:
      - synthesize(): retorna o áudio completo (mais simples)
      - stream(): gera chunks conforme produz (menor latência até o 1º som)
    """

    name: str = "base"
    # Idiomas suportados (ISO). Vazio = qualquer um.
    supported_langs: tuple[str, ...] = ()

    @abstractmethod
    def load(self) -> None:
        """Carrega o modelo na VRAM. Idempotente."""

    @abstractmethod
    def unload(self) -> None:
        """Libera a VRAM. Idempotente."""

    @abstractmethod
    def set_voice(self, reference_audio: Path) -> None:
        """Define a voz a ser clonada a partir de um arquivo de referência.

        O embedding do locutor é computado uma vez e reutilizado — clonagem
        zero-shot, sem treino e sem custo por frase.
        """

    @abstractmethod
    def synthesize(self, translation: Translation) -> SpeechChunk:
        """Sintetiza a tradução inteira de uma vez."""

    def stream(self, translation: Translation) -> Iterator[SpeechChunk]:
        """Sintetiza em chunks (menor latência).

        Padrão: cai para synthesize() num único chunk. Backends que suportam
        streaming nativo (ex: XTTS) sobrescrevem este método.
        """
        yield self.synthesize(translation)

    @property
    def is_loaded(self) -> bool:
        return getattr(self, "_loaded", False)

    @property
    def has_voice(self) -> bool:
        return getattr(self, "_voice_ref", None) is not None
