"""Orquestrador do pipeline em tempo real.

Modelo de execução: um worker por estágio, conectados por filas limitadas.
Isso dá paralelismo de pipeline — enquanto o TTS fala a frase N, o ASR/MT já
processam a N+1 — e backpressure natural (filas cheias seguram o estágio anterior).

    [captura mic] --audio--> [ASR] --texto--> [MT] --traducao--> [TTS] --> [playback]

Cada estágio roda numa thread porque as chamadas de GPU/IO são bloqueantes;
threads + filas são mais simples e robustas que asyncio para esse caso.

Cada item viaja num envelope `_Job` que carrega timestamps por estágio, para
medir latência ponta-a-ponta sem poluir os tipos públicos.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from babel.asr import ASRBackend
from babel.config import BabelConfig
from babel.core.types import AudioChunk, SpeechChunk, Transcript, Translation
from babel.mt import MTBackend
from babel.tts import TTSBackend

# Sentinela para encerrar os workers de forma limpa.
_STOP = object()


@dataclass
class Stages:
    """Os três backends já carregados, prontos para uso."""

    asr: ASRBackend
    mt: MTBackend
    tts: TTSBackend


@dataclass
class _Job:
    """Envelope interno: payload + cronometragem por estágio (segundos)."""

    audio: AudioChunk
    t_start: float
    transcript: Optional[Transcript] = None
    translation: Optional[Translation] = None
    timings: dict = field(default_factory=dict)  # {'asr','mt','tts','total'}


class Pipeline:
    """Conecta ASR -> MT -> TTS via filas e threads.

    Uso:
        pipe = Pipeline(stages, cfg, on_speech=play)
        pipe.start()
        pipe.feed(audio_chunk)   # do worker de captura do microfone
        ...
        pipe.stop()

    Cada SpeechChunk entregue a `on_speech` traz em `.metadata['timings']` as
    latências por estágio e a total (captura -> primeiro áudio).
    """

    def __init__(
        self,
        stages: Stages,
        cfg: BabelConfig,
        on_speech: Callable[[SpeechChunk], None],
    ) -> None:
        self.stages = stages
        self.cfg = cfg
        self.on_speech = on_speech

        qsize = cfg.pipeline.queue_size
        self._audio_q: queue.Queue = queue.Queue(maxsize=qsize)
        self._text_q: queue.Queue = queue.Queue(maxsize=qsize)
        self._trans_q: queue.Queue = queue.Queue(maxsize=qsize)

        self._threads: list[threading.Thread] = []
        self._running = False

    # ------------------------------------------------------------------ API

    def feed(self, audio: AudioChunk) -> None:
        """Entrega um bloco de áudio segmentado ao pipeline."""
        self._audio_q.put(_Job(audio=audio, t_start=time.monotonic()))

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._threads = [
            threading.Thread(target=self._asr_worker, name="asr", daemon=True),
            threading.Thread(target=self._mt_worker, name="mt", daemon=True),
            threading.Thread(target=self._tts_worker, name="tts", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        """Drena e encerra os workers em cascata."""
        if not self._running:
            return
        self._audio_q.put(_STOP)
        for t in self._threads:
            t.join(timeout=5)
        self._running = False

    # -------------------------------------------------------------- workers

    def _asr_worker(self) -> None:
        lang = self.cfg.asr.language
        while True:
            item = self._audio_q.get()
            if item is _STOP:
                self._text_q.put(_STOP)
                return
            t0 = time.monotonic()
            transcript = self.stages.asr.transcribe(item.audio, lang=lang)
            item.timings["asr"] = time.monotonic() - t0
            if transcript.text.strip():
                item.transcript = transcript
                self._text_q.put(item)

    def _mt_worker(self) -> None:
        tgt = self.cfg.pipeline.target_language
        while True:
            item = self._text_q.get()
            if item is _STOP:
                self._trans_q.put(_STOP)
                return
            tr = item.transcript
            t0 = time.monotonic()
            if tr.lang == tgt:  # já está no idioma de destino
                translation = Translation(
                    text=tr.text,
                    src_lang=tr.lang,
                    tgt_lang=tgt,
                    source_text=tr.text,
                    start_ts=tr.start_ts,
                    end_ts=tr.end_ts,
                )
            else:
                translation = self.stages.mt.translate(tr, tgt_lang=tgt)
            item.timings["mt"] = time.monotonic() - t0
            item.translation = translation
            self._trans_q.put(item)

    def _tts_worker(self) -> None:
        use_stream = self.cfg.tts.streaming
        while True:
            item = self._trans_q.get()
            if item is _STOP:
                return
            translation = item.translation
            t0 = time.monotonic()
            first = True
            chunks = (
                self.stages.tts.stream(translation)
                if use_stream
                else iter([self.stages.tts.synthesize(translation)])
            )
            for chunk in chunks:
                if first:
                    item.timings["tts"] = time.monotonic() - t0
                    item.timings["total"] = time.monotonic() - item.t_start
                    chunk.metadata["timings"] = item.timings
                    chunk.metadata["source"] = translation.source_text
                    chunk.metadata["translation"] = translation.text
                    chunk.metadata["src_lang"] = translation.src_lang
                    chunk.metadata["tgt_lang"] = translation.tgt_lang
                    first = False
                self.on_speech(chunk)
