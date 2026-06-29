"""Backend de tradução NLLB-200 (modo rápido).

NLLB-200 distilled 600M cobre 200 idiomas num único modelo, com baixa latência —
ideal para o pipeline em tempo real. Carregado via transformers em fp16 na GPU
(~1.2GB). Para máxima performance, uma conversão CTranslate2 pode ser adicionada
depois (ver ROADMAP).
"""

from __future__ import annotations

import time

from babel.config import MTConfig
from babel.core.types import Transcript, Translation
from babel.mt.base import MTBackend
from babel.mt.langs import to_flores


class NLLBTranslator(MTBackend):
    name = "nllb"

    def __init__(self, cfg: MTConfig) -> None:
        self.cfg = cfg
        self._loaded = False
        self._model = None
        self._tokenizer = None

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        use_cuda = self.cfg.device == "cuda" and torch.cuda.is_available()
        dtype = torch.float16 if use_cuda else torch.float32

        self._tokenizer = AutoTokenizer.from_pretrained(self.cfg.model)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.cfg.model, dtype=dtype)
        self._model.to("cuda" if use_cuda else "cpu")
        self._model.eval()
        self._device = "cuda" if use_cuda else "cpu"
        self._loaded = True

    def unload(self) -> None:
        if not self._loaded:
            return
        import torch

        self._model = None
        self._tokenizer = None
        self._loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def translate(self, transcript: Transcript, tgt_lang: str) -> Translation:
        if not self._loaded:
            self.load()
        import torch

        src_code = to_flores(transcript.lang)
        tgt_code = to_flores(tgt_lang)

        self._tokenizer.src_lang = src_code
        inputs = self._tokenizer(transcript.text, return_tensors="pt").to(self._device)
        bos = self._tokenizer.convert_tokens_to_ids(tgt_code)

        with torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                forced_bos_token_id=bos,
                max_new_tokens=256,
                num_beams=1,  # greedy = menor latência
            )
        text = self._tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

        return Translation(
            text=text,
            src_lang=transcript.lang,
            tgt_lang=tgt_lang,
            source_text=transcript.text,
            start_ts=transcript.start_ts,
            end_ts=transcript.end_ts,
        )
