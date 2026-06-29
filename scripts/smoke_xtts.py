"""Smoke test do XTTS-v2: baixa o modelo, carrega na GPU, clona uma voz de
referência e sintetiza uma frase em PT. Mede VRAM e latência.

Uso:
    python scripts/smoke_xtts.py [referencia.wav]

Sem argumento, baixa um sample de exemplo do repo do XTTS só para validar.
"""

import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):  # UTF-8 em terminais Windows legados
    try:
        _s.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

import torch

from babel.config import BabelConfig
from babel.core.types import Translation
from babel.tts import build_tts


def main() -> None:
    cfg = BabelConfig.load()

    # Referência: argumento da linha de comando ou sample de exemplo.
    if len(sys.argv) > 1:
        ref = Path(sys.argv[1])
    else:
        from huggingface_hub import hf_hub_download

        print("Baixando sample de referência de exemplo...")
        ref = Path(
            hf_hub_download(repo_id=cfg.tts.hf_repo, filename="samples/en_sample.wav")
        )
    print(f"Referência: {ref}")

    tts = build_tts(cfg.tts)

    t0 = time.monotonic()
    print("Carregando XTTS (baixa os pesos na 1ª vez)...")
    tts.load()
    print(f"  modelo carregado em {time.monotonic() - t0:.1f}s")

    if torch.cuda.is_available():
        vram = torch.cuda.memory_allocated() / 1024**3
        print(f"  VRAM alocada: {vram:.2f} GB")

    print("Computando latentes do locutor (clonagem)...")
    tts.set_voice(ref)

    text = "Olá! Esta é uma demonstração de clonagem de voz totalmente offline."
    translation = Translation(
        text=text, src_lang="pt", tgt_lang="pt", source_text=text, start_ts=0.0, end_ts=0.0
    )

    print("Sintetizando...")
    speech = tts.synthesize(translation)
    print(f"  síntese: {speech.latency:.2f}s para {speech.samples.shape[0] / speech.sample_rate:.1f}s de áudio")

    out = Path("out_smoke.wav")
    import soundfile as sf

    sf.write(str(out), speech.samples, speech.sample_rate)
    print(f"✓ Áudio salvo em {out.resolve()}")

    if torch.cuda.is_available():
        print(f"  VRAM pico: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()
