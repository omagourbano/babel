"""Backends de ASR e fábrica."""

from __future__ import annotations

from babel.asr.base import ASRBackend
from babel.config import ASRConfig

__all__ = ["ASRBackend", "build_asr"]


def build_asr(cfg: ASRConfig) -> ASRBackend:
    """Instancia o backend de ASR indicado na config (import preguiçoso)."""
    if cfg.backend == "faster_whisper":
        from babel.asr.faster_whisper_backend import FasterWhisperASR

        return FasterWhisperASR(cfg)
    raise ValueError(f"Backend de ASR desconhecido: {cfg.backend!r}")
