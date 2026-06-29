"""Teste do orquestrador com backends falsos (sem GPU/modelos).

Valida o fluxo ASR -> MT -> TTS e a fiação das filas usando stubs.
"""

import time

import numpy as np

from babel.config import BabelConfig
from babel.core.pipeline import Pipeline, Stages
from babel.core.types import AudioChunk, SpeechChunk, Transcript, Translation


class FakeASR:
    def transcribe(self, audio, lang=None):
        return Transcript(text="olá mundo", lang="pt", start_ts=0.0, end_ts=1.0)


class FakeMT:
    def translate(self, transcript, tgt_lang):
        return Translation(
            text="hello world",
            src_lang=transcript.lang,
            tgt_lang=tgt_lang,
            source_text=transcript.text,
            start_ts=transcript.start_ts,
            end_ts=transcript.end_ts,
        )


class FakeTTS:
    def synthesize(self, translation):
        return SpeechChunk(
            samples=np.zeros(100, dtype=np.float32), sample_rate=24000, text=translation.text
        )

    def stream(self, translation):
        yield self.synthesize(translation)


def test_end_to_end_flow():
    cfg = BabelConfig.load()
    cfg.tts.streaming = False
    received: list[SpeechChunk] = []

    pipe = Pipeline(
        Stages(asr=FakeASR(), mt=FakeMT(), tts=FakeTTS()),
        cfg,
        on_speech=received.append,
    )
    pipe.start()
    pipe.feed(
        AudioChunk(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000, start_ts=0.0, end_ts=1.0)
    )

    # Aguarda o item percorrer os três estágios.
    deadline = time.monotonic() + 5
    while not received and time.monotonic() < deadline:
        time.sleep(0.02)
    pipe.stop()

    assert len(received) == 1
    assert received[0].text == "hello world"
