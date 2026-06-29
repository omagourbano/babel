"""Compara a tradução NLLB (rápido) vs LLM Gemma-2-2B (natural) em frases
idiomáticas — onde a diferença de naturalidade fica evidente.

Uso: python scripts/smoke_llm.py
"""

import sys
import time

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

import torch

from babel.config import BabelConfig
from babel.core.types import Transcript
from babel.mt import build_mt

# Frases com gíria/idiomatismo PT-BR (NLLB tende a traduzir ao pé da letra).
PHRASES = [
    "Cara, que rolê massa! Bora marcar de novo?",
    "Ele chutou o balde e largou tudo.",
    "Tô de saco cheio dessa situação.",
    "Fica tranquilo que depois a gente se acerta.",
]


def vram_mb() -> int:
    import subprocess

    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    )
    return int(out.decode().strip().splitlines()[0])


def main() -> None:
    cfg = BabelConfig.load()
    cfg.mt.llm_dir = "E:\\babel-env\\models\\gemma"

    # NLLB
    cfg.mt.backend = "nllb"
    nllb = build_mt(cfg.mt)
    nllb.load()

    # LLM
    cfg.mt.backend = "llm"
    llm = build_mt(cfg.mt)
    t0 = time.monotonic()
    llm.load()
    print(f"Gemma carregado em {time.monotonic()-t0:.0f}s | VRAM total: {vram_mb()} MB\n")

    for p in PHRASES:
        src = Transcript(text=p, lang="pt", start_ts=0.0, end_ts=0.0)

        t0 = time.monotonic()
        out_nllb = nllb.translate(src, tgt_lang="en")
        dt_nllb = time.monotonic() - t0

        t0 = time.monotonic()
        out_llm = llm.translate(src, tgt_lang="en")
        dt_llm = time.monotonic() - t0

        print(f"PT:   {p}")
        print(f"NLLB ({dt_nllb:.2f}s): {out_nllb.text}")
        print(f"LLM  ({dt_llm:.2f}s): {out_llm.text}")
        print()


if __name__ == "__main__":
    main()
