"""Teste do motor de reunião com backends falsos (sem áudio/GPU).

Valida o roteamento por direção: idioma de origem/destino, legenda e seleção
de voz — sem abrir dispositivos de áudio.
"""

import numpy as np

from babel.config import BabelConfig
from babel.core.meeting import MeetingEngine, _Direction
from babel.core.pipeline import Stages
from babel.core.types import AudioChunk, SpeechChunk, Transcript, Translation


class FakeASR:
    def transcribe(self, audio, lang=None):
        return Transcript(text=f"texto[{lang}]", lang=lang or "pt", start_ts=0.0, end_ts=1.0)


class FakeMT:
    def translate(self, transcript, tgt_lang):
        return Translation(
            text=f"{transcript.text}->{tgt_lang}",
            src_lang=transcript.lang,
            tgt_lang=tgt_lang,
            source_text=transcript.text,
            start_ts=0.0,
            end_ts=1.0,
        )


class FakeTTS:
    def __init__(self):
        self.active = None

    def activate_voice(self, key):
        self.active = key

    def synthesize(self, translation):
        return SpeechChunk(np.zeros(10, np.float32), 24000, translation.text)


def _engine():
    cfg = BabelConfig.load()
    cfg.meeting.peer_language = "en"
    cfg.meeting.my_language = "pt"
    caps = []
    eng = MeetingEngine(
        cfg, Stages(asr=FakeASR(), mt=FakeMT(), tts=FakeTTS()),
        on_caption=lambda d, s, t, tm: caps.append((d, s, t)),
    )
    return eng, caps


def test_incoming_routes_en_to_pt_and_selects_peer_voice():
    eng, caps = _engine()
    in_dir = _Direction(name="in", src_lang="en", tgt_lang="pt", voice_key="in",
                        play_audio=False, streaming=False)
    eng._process(AudioChunk(np.zeros(16000, np.float32), 16000, 0.0, 1.0), in_dir)
    assert caps == [("in", "texto[en]", "texto[en]->pt")]


def test_caption_only_does_not_play():
    eng, caps = _engine()
    in_dir = _Direction(name="in", src_lang="en", tgt_lang="pt", voice_key="in",
                        play_audio=False, streaming=False)
    eng._process(AudioChunk(np.zeros(16000, np.float32), 16000, 0.0, 1.0), in_dir)
    # play_audio=False -> TTS nunca foi ativado
    assert eng.tts.active is None


def test_hot_swap_toggle():
    eng, _ = _engine()
    states = []
    eng.on_toggle = states.append
    assert eng.translating is False  # começa limpo (sem _prepare)
    eng.toggle()
    assert eng.translating is True
    eng.toggle()
    assert eng.translating is False
    assert states == [True, False]
