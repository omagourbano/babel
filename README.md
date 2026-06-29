# 🗼 Babel

**Tradutor fala-a-fala em tempo real, 100% offline, com a _sua_ voz.**

Babel escuta você falar, traduz e responde em voz alta — clonando seu timbre — sem
enviar nada para a nuvem. Pensado para rodar bem em GPUs modestas (testado em RTX 4060
8GB), modular e fácil de estender.

```
🎤 Você fala  →  ASR  →  Tradução  →  TTS (sua voz)  →  🔊 Saída traduzida
```

## ✨ Objetivos

- **100% offline** — nenhum dado sai da máquina. Roda em modo avião.
- **Voz natural, não robótica** — TTS neural com clonagem de voz zero-shot.
- **Tempo real** — pipeline paralelo frase-a-frase com baixa latência.
- **Cabe em 8GB** — gerenciamento ativo de VRAM, quantização int8/fp16.
- **Modular** — cada estágio (ASR / Tradução / TTS) é um backend plugável.
- **Amigável e livre** — open source, config declarativa, setup simples.

## 🧩 Stack padrão

| Estágio | Backend padrão | Alternativas |
|---|---|---|
| **ASR** (fala→texto) | [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) distil-large-v3 | whisper.cpp |
| **Tradução** | NLLB-200 distilled 600M *(rápido)* | LLM quantizado *(mais natural)* |
| **TTS + clone** | [XTTS-v2](https://github.com/idiap/coqui-ai-TTS) | F5-TTS, GPT-SoVITS |

Idiomas iniciais: **PT · EN · ES · FR · IT** (multilíngue por design).

## 🚀 Status

**Pipeline funcional.** Tradução fala→voz offline rodando ponta a ponta, validada
em RTX 4060 8GB (~5.2 GB no modo rápido, ~6.4 GB no modo natural). A captura ao
vivo por microfone está implementada; veja [ROADMAP.md](ROADMAP.md) para o que falta.

## 🎮 Uso

```bash
babel info                         # mostra config + GPU
babel record -o voices/eu.wav      # grava ~12s da sua voz para clonar
babel say "Olá!" -v voices/eu.wav  # texto -> fala na sua voz
babel translate "Bom dia" -t en    # texto -> texto
babel listen                       # fala -> texto (ao vivo)
babel run -v voices/eu.wav -t en   # 🎤 pipeline ao vivo: fale e ouça traduzido
babel meeting                      # 🤝 reunião bidirecional (Teams/Zoom)
babel devices                      # 🔌 lista dispositivos de áudio
babel setup                        # ⚙️ assistente de configuração
babel web                          # 🌐 painel ao vivo no navegador
```

**Modo reunião** (`babel meeting`): você fala em PT e o Teams ouve em EN (via cabo
virtual); a outra pessoa fala em EN e você ouve em PT + legenda. Configure os
dispositivos com `babel setup` e selecione o cabo virtual como microfone no Teams.

Modos de tradução (troque em `configs/local.yaml`): `mt.backend: nllb` (rápido) ou
`llm` (Gemma-2-2B, mais natural). Vozes (`tts.backend`): `xtts` (recomendado, 5
idiomas) ou `f5` (alternativo, licença permissiva — requer checkpoint do idioma).

## ⚙️ Instalação

> Requer Python 3.11, GPU NVIDIA com CUDA 12.x e ~7GB de VRAM livre.
> O transformers recente exige **torch ≥ 2.6** (wheels CUDA no índice `cu124`).

```bash
# 1. PyTorch com CUDA 12.4 (>=2.6 é necessário para carregar os modelos)
pip install "torch>=2.6" "torchaudio>=2.6" --index-url https://download.pytorch.org/whl/cu124

# 2. Babel + extras (asr = fala→texto, mt = tradução, tts = voz)
pip install -e ".[asr,mt,tts]"
```

> 💡 **Disco cheio no C:?** Aponte venv e caches para outro drive com espaço
> (veja `configs/local.yaml` para `tts.model_dir`, e use `HF_HOME` para o cache
> dos modelos HuggingFace).

## 📜 Licença

MIT — veja [LICENSE](LICENSE).
