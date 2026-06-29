"""Contrato dos backends de tradução (MT)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from babel.core.types import Transcript, Translation


class MTBackend(ABC):
    """Traduz texto de uma língua para outra.

    Dois modos previstos:
      - rápido: NLLB-200 distilled (baixa latência)
      - natural: LLM pequeno quantizado (tradução mais idiomática)

    Ambos implementam esta mesma interface e são trocáveis via config.
    """

    name: str = "base"

    @abstractmethod
    def load(self) -> None:
        """Carrega o modelo na VRAM. Idempotente."""

    @abstractmethod
    def unload(self) -> None:
        """Libera a VRAM. Idempotente."""

    @abstractmethod
    def translate(self, transcript: Transcript, tgt_lang: str) -> Translation:
        """Traduz um trecho para `tgt_lang` (código ISO)."""

    @property
    def is_loaded(self) -> bool:
        return getattr(self, "_loaded", False)
