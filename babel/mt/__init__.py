"""Backends de tradução e fábrica."""

from __future__ import annotations

from babel.config import MTConfig
from babel.mt.base import MTBackend

__all__ = ["MTBackend", "build_mt"]


def build_mt(cfg: MTConfig) -> MTBackend:
    """Instancia o backend de tradução indicado na config (import preguiçoso)."""
    if cfg.backend == "nllb":
        from babel.mt.nllb_backend import NLLBTranslator

        return NLLBTranslator(cfg)
    if cfg.backend == "llm":
        from babel.mt.llm_backend import LLMTranslator

        return LLMTranslator(cfg)
    raise ValueError(f"Backend de tradução desconhecido: {cfg.backend!r}")
