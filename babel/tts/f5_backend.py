"""Backend TTS alternativo baseado em F5-TTS.

⚠️ NÃO TESTADO neste projeto ainda (o XTTS é o backend validado e recomendado
para PT/EN/ES/FR/IT). O F5-TTS tem licença mais permissiva (CC-BY) e qualidade
no estado-da-arte, MAS o modelo base cobre apenas inglês e chinês — para os
demais idiomas é preciso um checkpoint da comunidade (configurável via
`tts.f5_ckpt` / `tts.f5_vocab`).

Este backend existe para demonstrar a arquitetura plugável e ficar pronto para
quando houver um checkpoint multilíngue/PT sólido. Para usá-lo:

    pip install f5-tts
    # configs/local.yaml:
    # tts:
    #   backend: f5
    #   f5_ckpt: E:\caminho\modelo_ptbr.safetensors
    #   f5_vocab: E:\caminho\vocab.txt

Saída: 24 kHz mono float32.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from babel.config import TTSConfig
from babel.core.types import SpeechChunk, Translation
from babel.tts.base import TTSBackend

F5_SAMPLE_RATE = 24000


class F5TTSBackend(TTSBackend):
    name = "f5"

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self._loaded = False
        self._f5 = None
        self._voice_ref: Path | None = None
        # F5 transcreve a referência sob demanda; cacheamos o transcript.
        self._ref_text: str = ""

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from f5_tts.api import F5TTS

        device = self.cfg.device if torch.cuda.is_available() else "cpu"
        self._f5 = F5TTS(
            model=self.cfg.f5_model,
            ckpt_file=str(self.cfg.f5_ckpt) if self.cfg.f5_ckpt else "",
            vocab_file=str(self.cfg.f5_vocab) if self.cfg.f5_vocab else "",
            device=device,
        )
        self._loaded = True
        if self.cfg.voice_reference:
            self.set_voice(self.cfg.voice_reference)

    def unload(self) -> None:
        if not self._loaded:
            return
        import torch

        self._f5 = None
        self._loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def set_voice(self, reference_audio: Path) -> None:
        ref = Path(reference_audio)
        if not ref.exists():
            raise FileNotFoundError(f"Áudio de referência não encontrado: {ref}")
        # ref_text vazio -> o F5 auto-transcreve a referência (zero-shot).
        self._voice_ref = ref
        self._ref_text = ""

    def synthesize(self, translation: Translation) -> SpeechChunk:
        if not self._loaded:
            self.load()
        if self._voice_ref is None:
            raise RuntimeError("Nenhuma voz definida. Chame set_voice(sample.wav).")

        t0 = time.monotonic()
        wav, sr, _ = self._f5.infer(
            ref_file=str(self._voice_ref),
            ref_text=self._ref_text,
            gen_text=translation.text,
        )
        samples = np.asarray(wav, dtype=np.float32).reshape(-1)
        return SpeechChunk(
            samples=samples,
            sample_rate=int(sr) or F5_SAMPLE_RATE,
            text=translation.text,
            latency=time.monotonic() - t0,
        )
