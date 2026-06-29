"""Smoke test do trecho Tradução -> TTS do pipeline.

Carrega NLLB + XTTS simultaneamente, traduz PT->EN e sintetiza na voz clonada.
Reporta a VRAM combinada — confirma que os estágios coexistem nos 8GB.

Uso: python scripts/smoke_mt_tts.py [referencia.wav]
"""

import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

import torch

from babel.config import BabelConfig
from babel.core.types import Transcript
from babel.mt import build_mt
from babel.tts import build_tts


def vram() -> float:
    return torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0


def main() -> None:
    cfg = BabelConfig.load()

    if len(sys.argv) > 1:
        ref = Path(sys.argv[1])
    else:
        from huggingface_hub import hf_hub_download

        ref = Path(hf_hub_download(repo_id=cfg.tts.hf_repo, filename="samples/en_sample.wav"))

    # --- Tradução ---
    mt = build_mt(cfg.mt)
    t0 = time.monotonic()
    mt.load()
    print(f"NLLB carregado em {time.monotonic() - t0:.1f}s | VRAM: {vram():.2f} GB")

    text_pt = "Bom dia! Hoje vamos construir um tradutor que fala com a minha própria voz."
    src = Transcript(text=text_pt, lang="pt", start_ts=0.0, end_ts=0.0)
    t0 = time.monotonic()
    translation = mt.translate(src, tgt_lang="en")
    dt = time.monotonic() - t0
    print(f"PT->EN ({dt:.2f}s): {translation.text!r}")

    # --- TTS na voz clonada ---
    tts = build_tts(cfg.tts)
    t0 = time.monotonic()
    tts.load()
    tts.set_voice(ref)
    print(f"XTTS carregado em {time.monotonic() - t0:.1f}s | VRAM combinada: {vram():.2f} GB")

    t0 = time.monotonic()
    speech = tts.synthesize(translation)
    audio_s = speech.samples.shape[0] / speech.sample_rate
    print(f"Síntese: {speech.latency:.2f}s para {audio_s:.1f}s de áudio (RTF={speech.latency/audio_s:.2f})")

    import soundfile as sf

    sf.write("out_mt_tts.wav", speech.samples, speech.sample_rate)
    print("Salvo em out_mt_tts.wav")
    if torch.cuda.is_available():
        print(f"VRAM pico total: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()
