"""Smoke test do pipeline COMPLETO (ASR + Tradução + TTS) sem microfone.

Pega um WAV falado, transcreve, traduz e re-sintetiza na voz clonada — com os
três modelos carregados simultaneamente. Reporta a VRAM total: o teste decisivo
de que tudo cabe nos 8GB da 4060.

Uso: python scripts/smoke_full.py [audio_falado.wav] [--to pt]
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

from babel.asr import build_asr
from babel.config import BabelConfig
from babel.core.audio_io import load_wav
from babel.core.types import AudioChunk
from babel.mt import build_mt
from babel.tts import build_tts


def vram() -> float:
    return torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0


def main() -> None:
    cfg = BabelConfig.load()
    tgt = "pt"
    args = [a for a in sys.argv[1:]]
    if "--to" in args:
        i = args.index("--to")
        tgt = args[i + 1]
        del args[i : i + 2]

    if args:
        wav_path = Path(args[0])
    else:
        from huggingface_hub import hf_hub_download

        wav_path = Path(hf_hub_download(repo_id=cfg.tts.hf_repo, filename="samples/en_sample.wav"))
    print(f"Áudio de entrada: {wav_path.name}")

    # Carrega os 3 estágios.
    asr, mt, tts = build_asr(cfg.asr), build_mt(cfg.mt), build_tts(cfg.tts)

    t0 = time.monotonic()
    asr.load()
    print(f"[1/3] ASR (Whisper) carregado | VRAM: {vram():.2f} GB ({time.monotonic()-t0:.0f}s)")
    t0 = time.monotonic()
    mt.load()
    print(f"[2/3] Tradução (NLLB) carregada | VRAM: {vram():.2f} GB ({time.monotonic()-t0:.0f}s)")
    t0 = time.monotonic()
    tts.load()
    tts.set_voice(wav_path)  # clona a própria voz do áudio de entrada
    print(f"[3/3] TTS (XTTS) carregado | VRAM: {vram():.2f} GB ({time.monotonic()-t0:.0f}s)")
    print(f"==> VRAM com os 3 modelos: {vram():.2f} GB\n")

    # Áudio -> 16 kHz mono para o Whisper.
    samples, sr = load_wav(wav_path, target_sr=16000)
    chunk = AudioChunk(samples=samples, sample_rate=16000, start_ts=0.0, end_ts=len(samples) / 16000)

    t0 = time.monotonic()
    transcript = asr.transcribe(chunk)
    print(f"ASR ({time.monotonic()-t0:.2f}s) [{transcript.lang}]: {transcript.text!r}")

    t0 = time.monotonic()
    translation = mt.translate(transcript, tgt_lang=tgt)
    print(f"Tradução ({time.monotonic()-t0:.2f}s) [->{tgt}]: {translation.text!r}")

    t0 = time.monotonic()
    speech = tts.synthesize(translation)
    audio_s = speech.samples.shape[0] / speech.sample_rate
    print(f"TTS ({speech.latency:.2f}s p/ {audio_s:.1f}s, RTF={speech.latency/audio_s:.2f})")

    import soundfile as sf

    sf.write("out_full.wav", speech.samples, speech.sample_rate)
    print("\n✓ Pipeline completo! Áudio salvo em out_full.wav")
    if torch.cuda.is_available():
        print(f"VRAM pico total: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()
