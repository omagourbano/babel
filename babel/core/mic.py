"""Captura de áudio com segmentação por VAD (Voice Activity Detection).

Em vez de transcrever pedaços de tamanho fixo, usamos o Silero VAD para detectar
fronteiras de fala: acumulamos áudio enquanto há voz e emitimos um AudioChunk
completo quando há uma pausa. Isso dá frases inteiras para o ASR/tradução.

Duas fontes:
  - stream_utterances()         -> microfone (sua voz)
  - stream_loopback_utterances()-> WASAPI loopback (o que toca no seu fone, ou
                                   seja, a voz da outra pessoa na reunião)

Áudio normalizado para 16 kHz mono (taxa nativa do Whisper e do Silero).
"""

from __future__ import annotations

import threading
from typing import Iterator, Optional

import numpy as np

from babel.core.types import AudioChunk

SAMPLE_RATE = 16000
# Silero processa janelas de exatamente 512 amostras a 16 kHz (~32 ms).
VAD_FRAME = 512


class _VadSession:
    """Segmenta um fluxo contínuo de frames de 512 amostras (16 kHz mono) em
    frases, devolvendo um AudioChunk quando uma frase termina."""

    def __init__(
        self,
        threshold: float,
        min_silence_ms: int,
        speech_pad_ms: int,
        max_utterance_s: float,
    ) -> None:
        from silero_vad import VADIterator, load_silero_vad

        self._vad = VADIterator(
            load_silero_vad(),
            threshold=threshold,
            sampling_rate=SAMPLE_RATE,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )
        self._max = max_utterance_s
        self._buf: list[np.ndarray] = []
        self._in_speech = False
        self._start_ts = 0.0
        self._total = 0

    def push(self, frame: np.ndarray) -> Optional[AudioChunk]:
        """Alimenta um frame de 512 amostras; retorna um AudioChunk no fim da frase."""
        import torch

        self._total += len(frame)
        now = self._total / SAMPLE_RATE
        res = self._vad(torch.from_numpy(frame.copy()))

        if res and "start" in res:
            self._in_speech = True
            self._buf = []
            self._start_ts = now
        if self._in_speech:
            self._buf.append(frame)

        too_long = self._in_speech and (now - self._start_ts) >= self._max
        if (res and "end" in res) or too_long:
            chunk = None
            if self._buf:
                samples = np.concatenate(self._buf)
                chunk = AudioChunk(samples, SAMPLE_RATE, self._start_ts, now, True)
            self._in_speech = False
            self._buf = []
            if too_long:
                self._vad.reset_states()
            return chunk
        return None


def stream_utterances(
    threshold: float = 0.5,
    min_silence_ms: int = 400,
    speech_pad_ms: int = 150,
    max_utterance_s: float = 20.0,
    stop_event: Optional[threading.Event] = None,
    device=None,
) -> Iterator[AudioChunk]:
    """Gera um AudioChunk por frase falada no microfone, até ser interrompido."""
    import sounddevice as sd

    sess = _VadSession(threshold, min_silence_ms, speech_pad_ms, max_utterance_s)
    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=VAD_FRAME, device=device
    ) as stream:
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            frame, _ = stream.read(VAD_FRAME)
            chunk = sess.push(frame.reshape(-1))
            if chunk is not None:
                yield chunk


def stream_loopback_utterances(
    device=None,
    threshold: float = 0.5,
    min_silence_ms: int = 400,
    speech_pad_ms: int = 150,
    max_utterance_s: float = 20.0,
    stop_event: Optional[threading.Event] = None,
    gate: Optional[threading.Event] = None,
) -> Iterator[AudioChunk]:
    """Captura via WASAPI loopback o que está tocando num dispositivo de SAÍDA
    (ex: seu fone) e segmenta em frases — usado para ouvir a outra pessoa.

    Usa a biblioteca `soundcard` (loopback nativo no Windows; entrega 16 kHz mono).

    Args:
        device: trecho do nome do dispositivo de SAÍDA a capturar (seu fone).
                None = alto-falante padrão do sistema.
        gate: se setado, descarta o áudio capturado (evita realimentação
              enquanto o próprio Babel reproduz a tradução no mesmo fone).
    """
    import soundcard as sc

    if device is not None:
        speaker = sc.get_speaker(str(device))
        if speaker is None:
            raise ValueError(f"Dispositivo de saída {device!r} não encontrado (soundcard).")
    else:
        speaker = sc.default_speaker()
    loopback_mic = sc.get_microphone(speaker.id, include_loopback=True)

    sess = _VadSession(threshold, min_silence_ms, speech_pad_ms, max_utterance_s)
    pending = np.zeros(0, dtype=np.float32)
    block = 1024

    with loopback_mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=block) as rec:
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            data = rec.record(numframes=block)  # (block, 1) float32 a 16 kHz
            if gate is not None and gate.is_set():
                # Babel está reproduzindo a tradução -> ignora para não realimentar.
                continue
            pending = np.concatenate([pending, data.reshape(-1).astype(np.float32)])
            while len(pending) >= VAD_FRAME:
                frame, pending = pending[:VAD_FRAME], pending[VAD_FRAME:]
                chunk = sess.push(frame)
                if chunk is not None:
                    yield chunk
