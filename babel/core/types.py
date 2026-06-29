"""Tipos de dados que fluem pelo pipeline.

A cadeia é: AudioChunk -> Transcript -> Translation -> SpeechChunk

Cada tipo carrega timestamps e metadados para permitir medição de latência
por estágio e sincronização frase-a-frase.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class AudioChunk:
    """Bloco de áudio capturado do microfone, já segmentado por VAD.

    `samples` é mono float32 em [-1, 1].
    """

    samples: np.ndarray
    sample_rate: int
    # Tempo (segundos, relógio monotônico) em que a fala começou/terminou.
    start_ts: float
    end_ts: float
    # Verdadeiro quando o VAD detectou fim de frase (não apenas um pedaço).
    is_final: bool = True

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass
class Transcript:
    """Resultado do ASR: texto reconhecido na língua de origem."""

    text: str
    lang: str  # código ISO detectado/forçado, ex: "pt"
    start_ts: float
    end_ts: float
    is_final: bool = True
    # Confiança média (0–1) quando o backend fornece.
    confidence: Optional[float] = None


@dataclass
class Translation:
    """Resultado da tradução: texto na língua de destino."""

    text: str
    src_lang: str
    tgt_lang: str
    source_text: str  # texto original, útil para legendas/debug
    start_ts: float
    end_ts: float


@dataclass
class SpeechChunk:
    """Áudio sintetizado pronto para reprodução."""

    samples: np.ndarray
    sample_rate: int
    text: str  # o que está sendo falado
    # Latência ponta-a-ponta (fala original -> 1º áudio) em segundos.
    latency: Optional[float] = None
    metadata: dict = field(default_factory=dict)
