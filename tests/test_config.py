"""Testes do sistema de configuração — leves, sem deps de ML."""

from pathlib import Path

from babel.config import BabelConfig


def test_defaults_load():
    cfg = BabelConfig.load()
    assert cfg.asr.backend == "faster_whisper"
    assert cfg.mt.backend == "nllb"
    assert cfg.tts.backend == "xtts"
    assert cfg.pipeline.target_language == "en"


def test_deep_merge_override(tmp_path: Path):
    local = tmp_path / "local.yaml"
    local.write_text(
        "pipeline:\n  target_language: es\nmt:\n  backend: llm\n", encoding="utf-8"
    )
    cfg = BabelConfig.load(local)
    # Override aplicado...
    assert cfg.pipeline.target_language == "es"
    assert cfg.mt.backend == "llm"
    # ...sem apagar os demais defaults.
    assert cfg.asr.backend == "faster_whisper"
    assert cfg.pipeline.queue_size == 8
