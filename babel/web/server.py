"""Servidor da Web UI — painel de controle do modo reunião.

Tudo local: o servidor carrega os modelos, roda o MeetingEngine (tradução
bidirecional + hot swap) e empurra eventos (legendas, latência, estado do hot
swap) para o navegador via websocket. A configuração (dispositivos, vozes,
idiomas) vem da própria UI.

A ponte thread -> asyncio usa `run_coroutine_threadsafe` para levar os eventos
das threads do motor até os websockets conectados.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import Optional

from babel.config import BabelConfig

STATIC_DIR = Path(__file__).parent / "static"


class BabelSession:
    """Estado vivo: modelos carregados e o motor de reunião."""

    def __init__(self, cfg: BabelConfig) -> None:
        self.cfg = cfg
        self._stages = None
        self._engine = None
        self.running = False
        self.loaded = False
        self.emit = lambda event: None  # definido pelo app

    # ----------------------------------------------------------- modelos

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
        self._stages = Stages(asr=asr, mt=mt, tts=tts)
        self.loaded = True

    def _apply(self, c: dict) -> None:
        """Aplica overrides vindos da UI na config (sem recarregar modelos)."""
        a, m, t, p = self.cfg.audio, self.cfg.meeting, self.cfg.tts, self.cfg.pipeline
        if "input_device" in c:
            a.input_device = c["input_device"]
        if "output_device" in c:
            a.output_device = c["output_device"]
        if "monitor_device" in c:
            m.monitor_device = c["monitor_device"]
        if c.get("speaker"):
            t.speaker = c["speaker"]
        if c.get("peer_voice"):
            m.peer_voice = c["peer_voice"]
        if c.get("target_language"):
            p.target_language = c["target_language"]
        if c.get("peer_language"):
            m.peer_language = c["peer_language"]
        if c.get("my_language"):
            m.my_language = c["my_language"]
            self.cfg.asr.language = c["my_language"]  # força o ASR da sua direção
        if c.get("incoming_mode"):
            m.incoming_mode = c["incoming_mode"]

    # ------------------------------------------------------------- ciclo

    def start(self, config: Optional[dict] = None) -> None:
        if self.running:
            return
        if config:
            self._apply(config)
        self.load_models()

        from babel.core.meeting import MeetingEngine

        def on_caption(direction, source, translated, timings):
            self.emit(
                {
                    "type": "caption",
                    "direction": direction,
                    "source": source,
                    "translation": translated,
                    "timings": timings,
                }
            )

        def on_toggle(active):
            self.emit({"type": "toggle", "translating": active})

        self._engine = MeetingEngine(
            self.cfg, self._stages, on_caption=on_caption, on_toggle=on_toggle
        )
        self._engine.start()
        self.running = True
        self.emit({"type": "status", "running": True, "translating": self._engine.translating})

    def stop(self) -> None:
        if not self.running:
            return
        if self._engine:
            self._engine.stop()
            self._engine = None
        self.running = False
        self.emit({"type": "status", "running": False})

    def toggle(self) -> None:
        if self._engine:
            self._engine.toggle()


def create_app(cfg: Optional[BabelConfig] = None):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    cfg = cfg or BabelConfig.load()
    session = BabelSession(cfg)
    clients: set[WebSocket] = set()
    loop: Optional[asyncio.AbstractEventLoop] = None

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal loop
        loop = asyncio.get_running_loop()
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
        if loop is not None:
            asyncio.run_coroutine_threadsafe(_broadcast(event), loop)

    session.emit = emit

    # --------------------------------------------------------------- REST

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/api/devices")
    async def api_devices() -> dict:
        from babel.core.audio_io import list_devices

        devs = list_devices()
        return {
            "inputs": [{"index": d["index"], "name": d["name"]} for d in devs if d["in"] > 0],
            "outputs": [{"index": d["index"], "name": d["name"]} for d in devs if d["out"] > 0],
        }

    @app.get("/api/config")
    async def api_config() -> dict:
        from babel.tts.xtts_backend import XTTS_SPEAKERS

        return {
            "voices": list(XTTS_SPEAKERS),
            "languages": ["pt", "en", "es", "fr", "it"],
            "incoming_modes": ["audio_caption", "caption", "audio"],
            "current": {
                "input_device": cfg.audio.input_device,
                "output_device": cfg.audio.output_device,
                "monitor_device": cfg.meeting.monitor_device,
                "speaker": cfg.tts.speaker,
                "peer_voice": cfg.meeting.peer_voice,
                "target_language": cfg.pipeline.target_language,
                "peer_language": cfg.meeting.peer_language,
                "my_language": cfg.meeting.my_language,
                "incoming_mode": cfg.meeting.incoming_mode,
                "hotkey": cfg.meeting.hotkey,
            },
            "running": session.running,
        }

    # ---------------------------------------------------------- websocket

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        clients.add(ws)
        await ws.send_json({"type": "status", "running": session.running})
        try:
            while True:
                msg = await ws.receive_json()
                action = msg.get("action")
                if action == "start":
                    await ws.send_json({"type": "status", "loading": True})
                    await asyncio.to_thread(session.start, msg.get("config"))
                elif action == "stop":
                    await asyncio.to_thread(session.stop)
                elif action == "toggle":
                    session.toggle()
        except WebSocketDisconnect:
            clients.discard(ws)
        except Exception:
            with suppress(Exception):
                clients.discard(ws)

    return app
