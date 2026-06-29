"""Backend de ASR baseado em faster-whisper (CTranslate2).

faster-whisper roda o Whisper via CTranslate2 — bem mais rápido e leve que a
implementação original. O modelo distil-large-v3 é multilíngue (cobre PT/EN/ES/
FR/IT) e roda em int8_float16 em ~1.5GB.

Espera áudio mono float32 a 16 kHz (taxa nativa do Whisper).
"""

from __future__ import annotations

from typing import Optional

from babel.asr.base import ASRBackend
from babel.config import ASRConfig
from babel.core.types import AudioChunk, Transcript

WHISPER_SAMPLE_RATE = 16000


class FasterWhisperASR(ASRBackend):
    name = "faster_whisper"

    def __init__(self, cfg: ASRConfig) -> None:
        self.cfg = cfg
        self._loaded = False
        self._model = None

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from faster_whisper import WhisperModel

        use_cuda = self.cfg.device == "cuda" and torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        # Em CPU, int8 puro; em GPU, a precisão configurada.
        compute_type = self.cfg.precision if use_cuda else "int8"

        self._model = WhisperModel(self.cfg.model, device=device, compute_type=compute_type)
        self._loaded = True

    def unload(self) -> None:
        if not self._loaded:
            return
        self._model = None
        self._loaded = False

    def transcribe(self, audio: AudioChunk, lang: Optional[str] = None) -> Transcript:
        if not self._loaded:
            self.load()

        # faster-whisper aceita numpy float32 mono a 16 kHz.
        language = lang or self.cfg.language  # None = detecção automática
        segments, info = self._model.transcribe(
            audio.samples,
            language=language,
            beam_size=1,  # greedy = menor latência
            vad_filter=False,  # a segmentação por VAD é feita na captura
        )
        text = "".join(seg.text for seg in segments).strip()

        return Transcript(
            text=text,
            lang=info.language,
            start_ts=audio.start_ts,
            end_ts=audio.end_ts,
            confidence=getattr(info, "language_probability", None),
        )
