"""Servidor da Web UI — painel ao vivo do pipeline.

Arquitetura (tudo local): o servidor captura o microfone e roda o pipeline em
threads; cada frase traduzida vira um evento JSON enviado ao navegador via
websocket (texto original, tradução e latências). O áudio na voz clonada toca
no próprio servidor (mesma máquina).

A ponte thread -> asyncio usa `run_coroutine_threadsafe` para empurrar eventos
das threads do pipeline para os websockets conectados.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Optional

from babel.config import BabelConfig

STATIC_DIR = Path(__file__).parent / "static"


class BabelSession:
    """Estado vivo: modelos carregados, pipeline e captura de microfone."""

    def __init__(self, cfg: BabelConfig) -> None:
        self.cfg = cfg
        self._stages = None
        self._pipeline = None
        self._mic_thread: Optional[threading.Thread] = None
        self._player = None
        self._stop_event = threading.Event()
        self.running = False
        self.loaded = False
        # Callback definido pelo app para difundir eventos aos websockets.
        self.emit = lambda event: None

    @property
    def has_voice(self) -> bool:
        return bool(self.cfg.tts.voice_reference)

    def load_models(self) -> None:
        if self.loaded:
            return
        from babel.asr import build_asr
        from babel.core.pipeline import Stages
        from babel.mt import build_mt
        from babel.tts import build_tts

        asr, mt, tts = build_asr(self.cfg.asr), build_mt(self.cfg.mt), build_tts(self.cfg.tts)
        asr.load()
        mt.load()
        tts.load()
        if self.cfg.tts.voice_reference:
            tts.set_voice(self.cfg.tts.voice_reference)
        self._stages = Stages(asr=asr, mt=mt, tts=tts)
        self.loaded = True

    def start(self, target_lang: Optional[str] = None) -> None:
        if self.running:
            return
        if target_lang:
            self.cfg.pipeline.target_language = target_lang
        self.load_models()

        from babel.core.audio_io import StreamPlayer
        from babel.core.mic import stream_utterances
        from babel.core.pipeline import Pipeline

        self._player = StreamPlayer()

        def on_speech(chunk) -> None:
            meta = chunk.metadata
            if meta.get("timings"):  # primeiro chunk: emite o evento de frase
                self.emit(
                    {
                        "type": "utterance",
                        "source": meta.get("source", ""),
                        "translation": meta.get("translation", ""),
                        "src_lang": meta.get("src_lang", ""),
                        "tgt_lang": meta.get("tgt_lang", ""),
                        "timings": meta.get("timings", {}),
                    }
                )
            self._player.feed(chunk.samples, chunk.sample_rate)

        self._pipeline = Pipeline(self._stages, self.cfg, on_speech=on_speech)
        self._pipeline.start()

        self._stop_event.clear()

        def mic_loop() -> None:
            for utt in stream_utterances(stop_event=self._stop_event):
                self._pipeline.feed(utt)

        self._mic_thread = threading.Thread(target=mic_loop, name="mic", daemon=True)
        self._mic_thread.start()
        self.running = True
        self.emit({"type": "status", "running": True, "target": self.cfg.pipeline.target_language})

    def stop(self) -> None:
        if not self.running:
            return
        self._stop_event.set()
        if self._mic_thread:
            self._mic_thread.join(timeout=3)
        if self._pipeline:
            self._pipeline.stop()
        if self._player:
            self._player.close()
            self._player = None
        self.running = False
        self.emit({"type": "status", "running": False})


def create_app(cfg: Optional[BabelConfig] = None):
    from contextlib import asynccontextmanager

    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    cfg = cfg or BabelConfig.load()
    session = BabelSession(cfg)

    clients: set[WebSocket] = set()
    loop: Optional[asyncio.AbstractEventLoop] = None

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal loop
        loop = asyncio.get_running_loop()  # ponte para os eventos das threads
        yield

    app = FastAPI(title="Babel", lifespan=lifespan)

    async def _broadcast(event: dict) -> None:
        dead = []
        for ws in clients:
            try:
                await ws.send_json(event)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)

    def emit(event: dict) -> None:
        # Chamado de threads do pipeline: agenda o broadcast no loop asyncio.
        if loop is not None:
            asyncio.run_coroutine_threadsafe(_broadcast(event), loop)

    session.emit = emit

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        clients.add(ws)
        await ws.send_json(
            {
                "type": "state",
                "loaded": session.loaded,
                "running": session.running,
                "has_voice": session.has_voice,
                "target": cfg.pipeline.target_language,
            }
        )
        try:
            while True:
                msg = await ws.receive_json()
                action = msg.get("action")
                if action == "start":
                    await ws.send_json({"type": "status", "loading": True})
                    await asyncio.to_thread(session.start, msg.get("target"))
                elif action == "stop":
                    await asyncio.to_thread(session.stop)
        except WebSocketDisconnect:
            clients.discard(ws)

    return app
