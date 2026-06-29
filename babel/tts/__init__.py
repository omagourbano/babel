"""Backends de TTS e fábrica."""

from __future__ import annotations

from babel.config import TTSConfig
from babel.tts.base import TTSBackend

__all__ = ["TTSBackend", "build_tts"]


def build_tts(cfg: TTSConfig) -> TTSBackend:
    """Instancia o backend de TTS indicado na config (import preguiçoso)."""
    if cfg.backend == "xtts":
        from babel.tts.xtts_backend import XTTSBackend

        return XTTSBackend(cfg)
    if cfg.backend == "f5":
        from babel.tts.f5_backend import F5TTSBackend

        return F5TTSBackend(cfg)
    raise ValueError(f"Backend de TTS desconhecido: {cfg.backend!r}")
