"""Mede o uso REAL de VRAM com os 3 modelos carregados (via nvidia-smi),
incluindo a memória do CTranslate2 que o PyTorch não contabiliza.
"""

import subprocess
import sys

from babel.asr import build_asr
from babel.config import BabelConfig
from babel.mt import build_mt
from babel.tts import build_tts


def gpu_used_mb() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    )
    return int(out.decode().strip().splitlines()[0])


def main() -> None:
    cfg = BabelConfig.load()
    base = gpu_used_mb()
    print(f"VRAM base (antes): {base} MB")

    asr = build_asr(cfg.asr)
    asr.load()
    # Força a inicialização real da GPU no CTranslate2 com uma transcrição vazia.
    import numpy as np

    from babel.core.types import AudioChunk

    asr.transcribe(AudioChunk(np.zeros(16000, dtype=np.float32), 16000, 0.0, 1.0))
    print(f"+ Whisper: {gpu_used_mb()} MB")

    mt = build_mt(cfg.mt)
    mt.load()
    print(f"+ NLLB:    {gpu_used_mb()} MB")

    tts = build_tts(cfg.tts)
    tts.load()
    print(f"+ XTTS:    {gpu_used_mb()} MB")

    total = gpu_used_mb()
    print(f"\n==> VRAM total real: {total} MB ({total/1024:.2f} GB) de 8188 MB")
    print(f"    Folga: {8188 - total} MB")


if __name__ == "__main__":
    main()
