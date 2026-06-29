"""Entrada/saída de áudio: gravação de microfone e reprodução.

Usa `sounddevice` (PortAudio) — instalado com o extra [asr]. Imports preguiçosos
para não exigir a dependência em quem só usa TTS de texto.

Convenção interna: áudio é sempre mono float32 em [-1, 1].
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np


def list_devices() -> list[dict]:
    """Lista os dispositivos de áudio (com índice, nome e nº de canais)."""
    import sounddevice as sd

    out = []
    for i, d in enumerate(sd.query_devices()):
        out.append(
            {
                "index": i,
                "name": d["name"],
                "in": d["max_input_channels"],
                "out": d["max_output_channels"],
            }
        )
    return out


def record_sample(
    seconds: float = 10.0, sample_rate: int = 22050, device=None
) -> np.ndarray:
    """Grava `seconds` de áudio do microfone (padrão ou `device` indicado).

    Ideal para capturar um sample de voz para clonagem (10-15s de fala limpa,
    sem ruído de fundo, num ritmo natural).
    """
    import sounddevice as sd

    frames = int(seconds * sample_rate)
    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32", device=device)
    sd.wait()
    return audio.reshape(-1)


def play(samples: np.ndarray, sample_rate: int, blocking: bool = True, device=None) -> None:
    """Reproduz áudio no dispositivo de saída (padrão ou `device`), de uma vez."""
    import sounddevice as sd

    sd.play(samples, samplerate=sample_rate, device=device)
    if blocking:
        sd.wait()


class StreamPlayer:
    """Reprodução contínua e sem cortes de chunks que chegam aos poucos.

    Geração e reprodução ficam desacopladas: `feed()` (chamado pela thread do
    TTS) só enfileira; uma thread interna escreve num OutputStream contínuo. Como
    o TTS gera mais rápido que o tempo real, a fila fica à frente e não há
    underrun (que é o que causa o "picotar" quando se toca chunk a chunk).
    """

    def __init__(self, device=None, sample_rate: int | None = None) -> None:
        self._q: queue.Queue = queue.Queue()
        self._stream = None
        self._sr: int | None = sample_rate  # se fixo, fontes com outra taxa são reamostradas
        self._fixed = sample_rate is not None
        self._device = device  # índice/nome do dispositivo de saída (None = padrão)
        self._thread = threading.Thread(target=self._run, name="playback", daemon=True)
        self._thread.start()

    def feed(self, samples: np.ndarray, sample_rate: int) -> None:
        if self._fixed and sample_rate != self._sr:
            samples = _resample(samples, sample_rate, self._sr)
        elif self._sr is None:
            self._sr = sample_rate
        self._q.put(samples)

    def _run(self) -> None:
        import sounddevice as sd

        while True:
            samples = self._q.get()
            if samples is None:  # sentinela de encerramento
                break
            if self._stream is None:
                self._stream = sd.OutputStream(
                    samplerate=self._sr, channels=1, dtype="float32", device=self._device
                )
                self._stream.start()
            self._stream.write(samples)

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=5)
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()


def save_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Salva áudio em WAV (float32). Requer soundfile (extra [tts])."""
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, sample_rate)


def load_wav(path: Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Carrega um WAV como mono float32. Reamostra se `target_sr` for dado."""
    import soundfile as sf

    samples, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if samples.ndim > 1:  # estéreo -> mono
        samples = samples.mean(axis=1)
    if target_sr and sr != target_sr:
        samples = _resample(samples, sr, target_sr)
        sr = target_sr
    return samples, sr


def _resample(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Reamostragem linear simples (suficiente para referência de voz)."""
    if src_sr == dst_sr:
        return samples
    duration = len(samples) / src_sr
    n_dst = int(round(duration * dst_sr))
    x_old = np.linspace(0.0, duration, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, duration, num=n_dst, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)
