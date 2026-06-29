"""Modo reunião — tradução bidirecional simultânea num único processo.

Duas direções compartilham os MESMOS modelos (ASR/MT/TTS), processadas em série
por um único worker. Reuniões são por turnos (uma pessoa fala por vez), então a
serialização evita chamadas concorrentes à GPU (que não são thread-safe) e mantém
tudo dentro do orçamento de VRAM.

    VOCÊ (mic)        --PT->EN-->  cabo virtual (vira microfone no Teams)
    OUTRA (loopback)  --EN->PT-->  seu fone (áudio) + legenda

Realimentação: o áudio traduzido da outra pessoa toca no seu fone, que é o mesmo
que o loopback captura. Um "gate" descarta a captura enquanto o Babel reproduz.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from babel.config import BabelConfig
from babel.core.audio_io import StreamPlayer, play
from babel.core.mic import stream_loopback_utterances
from babel.core.pipeline import Stages


@dataclass
class _Direction:
    name: str  # "out" (você) | "in" (outra pessoa)
    src_lang: Optional[str]
    tgt_lang: str
    voice_key: str
    play_audio: bool
    streaming: bool
    output_device: object = None  # para reprodução bloqueante (entrada)
    player: Optional[StreamPlayer] = None  # para streaming (saída)


class MeetingEngine:
    """Orquestra as duas direções com modelos compartilhados.

    on_caption(direction_name, source_text, translated_text) é chamado por frase.
    """

    def __init__(
        self,
        cfg: BabelConfig,
        stages: Stages,
        on_caption: Callable[[str, str, str, dict], None],
        on_toggle: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.asr, self.mt, self.tts = stages.asr, stages.mt, stages.tts
        self.on_caption = on_caption
        self.on_toggle = on_toggle or (lambda active: None)

        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._gate = threading.Event()  # setado enquanto reproduz a tradução de entrada
        # Hot swap: quando setado, traduz; quando limpo, passa o áudio original.
        self._translating = threading.Event()
        self._threads: list[threading.Thread] = []
        self._hotkey = None
        self._out_dir: Optional[_Direction] = None
        self._in_dir: Optional[_Direction] = None

    @property
    def translating(self) -> bool:
        return self._translating.is_set()

    # ------------------------------------------------------------------ setup

    def _prepare(self) -> None:
        m = self.cfg.meeting

        # Voz de saída (você): voz embutida configurada ou clone.
        if self.cfg.tts.speaker:
            self.tts.prepare_voice("out", speaker=self.cfg.tts.speaker)
        elif self.cfg.tts.voice_reference:
            self.tts.prepare_voice("out", reference=self.cfg.tts.voice_reference)
        else:
            raise RuntimeError("Defina tts.speaker ou tts.voice_reference para a sua voz.")

        # Voz de entrada (outra pessoa): timbre distinto.
        self.tts.prepare_voice("in", speaker=m.peer_voice)

        # Estado inicial do hot swap.
        if m.start_translating:
            self._translating.set()

        # Saída para o cabo a taxa fixa (24 kHz do TTS); o passthrough do mic
        # (16 kHz) é reamostrado para esta taxa automaticamente.
        out_player = StreamPlayer(device=self.cfg.audio.output_device, sample_rate=24000)
        self._out_dir = _Direction(
            name="out",
            src_lang=self.cfg.asr.language or m.my_language,
            tgt_lang=self.cfg.pipeline.target_language,
            voice_key="out",
            play_audio=True,
            streaming=True,
            player=out_player,
        )
        self._in_dir = _Direction(
            name="in",
            src_lang=m.peer_language,
            tgt_lang=m.my_language,
            voice_key="in",
            play_audio=m.incoming_mode in ("audio", "audio_caption"),
            streaming=False,  # bloqueante para controlar o gate de realimentação
            output_device=m.monitor_device,
        )

    # ------------------------------------------------------------------- run

    def start(self) -> None:
        self._prepare()
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._worker, name="meeting-worker", daemon=True),
            threading.Thread(target=self._mic_producer, name="meeting-mic", daemon=True),
            threading.Thread(target=self._loopback_producer, name="meeting-loop", daemon=True),
        ]
        for t in self._threads:
            t.start()
        self._hotkey = self._start_hotkey()

    def stop(self) -> None:
        self._stop.set()
        self._q.put(None)
        if self._hotkey is not None:
            try:
                self._hotkey.stop()
            except Exception:
                pass
        for t in self._threads:
            t.join(timeout=5)
        if self._out_dir and self._out_dir.player:
            self._out_dir.player.close()

    # --------------------------------------------------------------- hot swap

    def toggle(self) -> None:
        """Alterna entre tradução e áudio original (hot swap)."""
        if self._translating.is_set():
            self._translating.clear()
        else:
            self._translating.set()
        self.on_toggle(self._translating.is_set())

    def _start_hotkey(self):
        """Registra o atalho global. Silencioso se pynput não estiver instalado."""
        try:
            from pynput import keyboard
        except ImportError:
            self.on_toggle(self._translating.is_set())  # informa estado mesmo sem hotkey
            return None
        try:
            hk = keyboard.GlobalHotKeys({self.cfg.meeting.hotkey: self.toggle})
            hk.start()
            return hk
        except Exception:
            return None

    # -------------------------------------------------------------- producers

    def _mic_producer(self) -> None:
        """Lê o microfone frame a frame. Traduzindo: segmenta por VAD e enfileira.
        Original (passthrough): manda o áudio bruto direto para o cabo."""
        import sounddevice as sd

        from babel.core.mic import SAMPLE_RATE, VAD_FRAME, _VadSession

        sess = _VadSession(0.5, 400, 150, 20.0)
        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=VAD_FRAME, device=self.cfg.audio.input_device,
        ) as stream:
            while not self._stop.is_set():
                frame, _ = stream.read(VAD_FRAME)
                frame = frame.reshape(-1)
                if self._translating.is_set():
                    chunk = sess.push(frame)
                    if chunk is not None:
                        self._q.put((chunk, self._out_dir))
                else:
                    # Passthrough: sua voz original vai direto para o cabo (Teams).
                    self._out_dir.player.feed(frame, SAMPLE_RATE)

    def _loopback_producer(self) -> None:
        for utt in stream_loopback_utterances(
            device=self.cfg.meeting.monitor_device, stop_event=self._stop, gate=self._gate
        ):
            if self._translating.is_set():  # no original, você ouve a pessoa direto
                self._q.put((utt, self._in_dir))

    # ----------------------------------------------------------------- worker

    def _worker(self) -> None:
        while not self._stop.is_set():
            job = self._q.get()
            if job is None:
                return
            self._process(*job)

    def _process(self, audio, d: _Direction) -> None:
        """Processa uma frase numa direção (ASR -> MT -> legenda -> TTS)."""
        t0 = time.monotonic()
        transcript = self.asr.transcribe(audio, lang=d.src_lang)
        if not transcript.text.strip():
            return
        t_asr = time.monotonic() - t0
        t1 = time.monotonic()
        translation = self.mt.translate(transcript, d.tgt_lang)
        t_mt = time.monotonic() - t1
        self.on_caption(d.name, transcript.text, translation.text, {"asr": t_asr, "mt": t_mt})

        if not d.play_audio:
            return
        self.tts.activate_voice(d.voice_key)
        if d.streaming:
            for chunk in self.tts.stream(translation):
                d.player.feed(chunk.samples, chunk.sample_rate)
        else:
            # Entrada: reprodução bloqueante com gate (evita realimentação).
            self._gate.set()
            try:
                speech = self.tts.synthesize(translation)
                play(speech.samples, speech.sample_rate, blocking=True, device=d.output_device)
                time.sleep(0.3)  # cauda do buffer do dispositivo
            finally:
                self._gate.clear()
