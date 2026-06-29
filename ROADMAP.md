# 🗺️ Roadmap

Plano de construção incremental. Cada fase entrega algo testável.

## Fase 0 — Fundação ✅
- [x] Estrutura do projeto e abstrações plugáveis (`ASRBackend`, `MTBackend`, `TTSBackend`)
- [x] Sistema de config declarativo (YAML + validação)
- [x] Tipos de dados do pipeline (`AudioChunk`, `Transcript`, `Translation`, `SpeechChunk`)
- [x] Esqueleto do orquestrador (workers + filas)

## Fase 1 — Vertical slice (texto→fala) ✅
- [x] Backend TTS **XTTS-v2** com clonagem de voz (zero-shot, streaming)
- [x] CLI `babel say "texto" --voice meu_sample.wav` → áudio na sua voz
- [x] CLI `babel record` para capturar sample de voz
- [x] Validado na RTX 4060: **1.78 GB VRAM**, síntese **2.5× mais rápida que tempo real**
- [ ] Gerenciador de VRAM dedicado (load/unload automático em ociosidade)

## Fase 2 — Tradução
- [x] Backend MT **NLLB-600M** (modo rápido) — validado: 1.15GB, PT→EN em 0.77s
- [x] CLI `babel translate` texto→texto, trocável via config
- [x] Validado NLLB+XTTS juntos: **3.0GB VRAM combinada** (cabe folgado)
- [x] Backend MT **LLM quantizado** (modo natural) — Gemma-2-2B it via llama.cpp
- [x] Validado: tradução muito mais idiomática que NLLB, 0.2–0.9s/frase, ~2.4GB
- [x] Pipeline ao vivo com LLM: ~6.4GB / 8GB (cabe com folga)

## Fase 3 — Captura de fala ✅
- [x] Captura de microfone + VAD Silero (segmentação frase-a-frase)
- [x] Backend ASR **faster-whisper** distil-large-v3
- [x] CLI `babel listen` fala→texto
- [ ] ⚠️ Validar captura ao vivo em hardware com microfone (ambiente de dev é headless)

## Fase 4 — Pipeline completo em tempo real
- [x] Orquestração paralela dos 3 estágios (workers + filas)
- [x] `babel run` — loop fala→tradução→voz ao vivo (código completo)
- [x] **Validado por arquivo:** ASR+NLLB+XTTS juntos = **5.24GB / 8GB** (2.8GB de folga)
- [x] Transcrição perfeita + tradução natural + voz clonada, tudo offline
- [ ] ⚠️ Validar `babel run` ao vivo com microfone real
- [ ] Métricas de latência por estágio na saída

## Fase 6 — Uso em reunião (Teams/Zoom) ✅ código
- [x] Seleção de dispositivos de áudio (`babel devices`, config `audio.*`)
- [x] Assistente de configuração (`babel setup`)
- [x] Saída roteável para cabo virtual (vira microfone no Teams)
- [x] Captura por loopback (soundcard) da outra pessoa
- [x] Modo reunião bidirecional (`babel meeting`) com modelos compartilhados
- [x] Tradução de entrada: áudio + legenda / só legenda / só áudio
- [x] Gate anti-realimentação (loopback x reprodução)
- [ ] ⚠️ Validar com microfone/fone reais em reunião

## Fase 5 — Polimento
- [ ] Web UI simples (FastAPI + websockets)
- [ ] Perfis de voz salvos
- [ ] Benchmark de VRAM/latência e tuning
- [ ] Documentação de contribuição

## Decisões travadas
- **Entrada:** microfone (usuário falando)
- **Idiomas:** PT · EN · ES · FR · IT
- **Tradução:** dois modos trocáveis (NLLB rápido / LLM natural)
- **Alvo de hardware:** RTX 4060 8GB (Laptop) → ~7GB úteis
