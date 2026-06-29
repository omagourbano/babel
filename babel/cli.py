"""Interface de linha de comando do Babel.

    babel info                      # mostra config + ambiente (GPU)
    babel say "olá" -v voz.wav      # texto -> fala na sua voz   (Fase 1)
    babel translate "olá" -t en     # texto -> texto             (Fase 2)
    babel listen                    # fala -> texto              (Fase 3)
    babel run -v voz.wav            # pipeline ao vivo completo   (Fase 4)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

# Em terminais Windows com codepage legado (cp1252), prints com acentos/símbolos
# quebram. Força UTF-8 na saída para uma experiência consistente.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from babel import __version__
from babel.config import BabelConfig

app = typer.Typer(
    add_completion=False,
    help="🗼 Babel — tradutor fala-a-fala offline com clonagem de voz.",
)
console = Console()


def _load_cfg(config: Optional[Path]) -> BabelConfig:
    return BabelConfig.load(config)


@app.command()
def info(config: Optional[Path] = typer.Option(None, "--config", "-c")) -> None:
    """Mostra a configuração ativa e o estado do ambiente."""
    cfg = _load_cfg(config)

    table = Table(show_header=False, box=None, padding=(0, 2, 0, 0))
    table.add_row("[bold]ASR[/]", f"{cfg.asr.backend} · {cfg.asr.model} ({cfg.asr.precision})")
    table.add_row("[bold]Tradução[/]", f"{cfg.mt.backend} · {cfg.mt.model} ({cfg.mt.precision})")
    table.add_row("[bold]TTS[/]", f"{cfg.tts.backend} · {cfg.tts.model}")
    voice = cfg.tts.speaker or cfg.tts.voice_reference or "[dim]nenhuma definida[/]"
    table.add_row("[bold]Voz[/]", str(voice))
    table.add_row("[bold]Destino[/]", cfg.pipeline.target_language)
    table.add_row("[bold]Mic[/]", str(cfg.audio.input_device or "[dim]padrão[/]"))
    table.add_row("[bold]Saída[/]", str(cfg.audio.output_device or "[dim]padrão[/]"))
    table.add_row("[bold]VRAM[/]", f"orçamento {cfg.vram.budget_mb} MB")

    console.print(Panel(table, title=f"Babel v{__version__}", expand=False))
    _print_gpu()


def _print_gpu() -> None:
    """Reporta a GPU detectada, se torch estiver instalado."""
    try:
        import torch
    except ImportError:
        console.print("[yellow]torch não instalado — rode em CPU ou instale os extras.[/]")
        return

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        console.print(f"[green]✓ GPU:[/] {name} ({total:.1f} GB)")
    else:
        console.print("[yellow]CUDA indisponível — usando CPU (lento).[/]")


@app.command()
def say(
    text: str,
    voice: Optional[Path] = typer.Option(None, "--voice", "-v", help="Sample de voz a clonar"),
    speaker: Optional[str] = typer.Option(None, "--speaker", "-s", help="Voz embutida (ver babel voices)"),
    out: Path = typer.Option(Path("out.wav"), "--out", "-o"),
    lang: str = typer.Option("pt", "--lang", "-l"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Sintetiza texto em fala (voz clonada com --voice ou embutida com --speaker)."""
    from babel.core.types import Translation
    from babel.tts import build_tts

    cfg = _load_cfg(config)
    if voice:
        cfg.tts.voice_reference = voice
    if speaker:
        cfg.tts.speaker = speaker

    tts = build_tts(cfg.tts)
    with console.status("Carregando TTS..."):
        tts.load()
        if cfg.tts.speaker:
            tts.set_speaker(cfg.tts.speaker)
        elif cfg.tts.voice_reference:
            tts.set_voice(cfg.tts.voice_reference)

    translation = Translation(
        text=text, src_lang=lang, tgt_lang=lang, source_text=text, start_ts=0.0, end_ts=0.0
    )
    with console.status("Sintetizando..."):
        speech = tts.synthesize(translation)

    _write_wav(out, speech.samples, speech.sample_rate)
    console.print(f"[green]✓[/] Áudio salvo em {out}")


@app.command()
def translate(
    text: str,
    target: str = typer.Option("en", "--target", "-t"),
    source: Optional[str] = typer.Option(None, "--source", "-s"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Traduz texto para outro idioma. [Fase 2]"""
    from babel.core.types import Transcript
    from babel.mt import build_mt

    cfg = _load_cfg(config)
    mt = build_mt(cfg.mt)
    with console.status("Carregando tradutor..."):
        mt.load()

    transcript = Transcript(text=text, lang=source or "pt", start_ts=0.0, end_ts=0.0)
    result = mt.translate(transcript, tgt_lang=target)
    console.print(result.text)


@app.command()
def setup() -> None:
    """Assistente de configuração: escolhe dispositivos, idioma e voz e salva no config."""
    import yaml

    from babel.config import CONFIG_DIR
    from babel.core.audio_io import list_devices

    console.print("[bold]🗼 Configuração do Babel[/] — preparando para uso (ex.: Teams)\n")
    devs = list_devices()

    # 1) Microfone
    console.print("[bold]1) Microfone (sua voz):[/]")
    for d in devs:
        if d["in"] > 0:
            console.print(f"  [cyan]{d['index']:>2}[/] {d['name']}")
    in_idx = typer.prompt("Índice do microfone", type=int)

    # 2) Saída
    console.print("\n[bold]2) Saída do áudio traduzido:[/]")
    console.print("[dim]Para falar no Teams/Zoom, escolha o CABLE Input (cabo virtual).[/]")
    for d in devs:
        if d["out"] > 0:
            hint = "  [green]← cabo virtual (Teams)[/]" if "cable" in d["name"].lower() else ""
            console.print(f"  [cyan]{d['index']:>2}[/] {d['name']}{hint}")
    out_idx = typer.prompt("Índice da saída", type=int)

    # 3) Idioma de destino
    tgt = typer.prompt("\n3) Traduzir para qual idioma (en/es/fr/it/pt)", default="en")

    # 4) Voz
    console.print("\n[bold]4) Voz da saída[/] (Enter = usar sua voz clonada)")
    speaker = typer.prompt(
        "Nome da voz embutida (ex.: Craig Gutsy)", default="", show_default=False
    ).strip()

    # Atualiza configs/local.yaml preservando o que já existe.
    local_file = CONFIG_DIR / "local.yaml"
    data: dict = {}
    if local_file.exists():
        with open(local_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    data.setdefault("audio", {})
    # Salva por índice (preciso); o nome vai como comentário de referência.
    data["audio"]["input_device"] = in_idx
    data["audio"]["output_device"] = out_idx
    console.print(
        f"[dim]  entrada [{in_idx}] {devs[in_idx]['name']}\n"
        f"  saída   [{out_idx}] {devs[out_idx]['name']}[/]"
    )
    data.setdefault("pipeline", {})["target_language"] = tgt
    tts = data.setdefault("tts", {})
    if speaker:
        tts["speaker"] = speaker
    else:
        tts.pop("speaker", None)  # volta a usar a voz clonada

    with open(local_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    console.print(f"\n[green]✓ Configuração salva em {local_file}[/]")
    console.print("Confira com [cyan]babel info[/] e rode [cyan]babel run[/].")


@app.command()
def devices() -> None:
    """Lista os dispositivos de áudio (entrada e saída) com seus índices."""
    from babel.core.audio_io import list_devices

    devs = list_devices()
    ins = Table(title="🎤 Entrada (microfones / captura)", show_lines=False)
    ins.add_column("Índice", justify="right")
    ins.add_column("Nome")
    outs = Table(title="🔊 Saída (alto-falantes / cabos virtuais)", show_lines=False)
    outs.add_column("Índice", justify="right")
    outs.add_column("Nome")
    for d in devs:
        if d["in"] > 0:
            ins.add_row(str(d["index"]), d["name"])
        if d["out"] > 0:
            outs.add_row(str(d["index"]), d["name"])
    console.print(ins)
    console.print(outs)
    console.print(
        "\nUse no config (audio.input_device / audio.output_device) o índice ou "
        "parte do nome.\nPara reunião: saída = [bold]CABLE Input[/] (vira mic no Teams)."
    )


@app.command()
def voices(
    gallery: bool = typer.Option(False, "--gallery", help="Gera amostras .wav de cada voz"),
    text: str = typer.Option(
        "Hi there, this is a sample of my voice. How does it sound to you?",
        "--text",
    ),
    only: Optional[str] = typer.Option(None, "--only", help="Filtra nomes (separados por vírgula)"),
    out_dir: Path = typer.Option(Path("voices_gallery"), "--out", "-o"),
    lang: str = typer.Option("en", "--lang", "-l"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Lista as vozes de estúdio embutidas do XTTS (e opcionalmente gera amostras)."""
    from babel.core.types import Translation
    from babel.tts import build_tts

    cfg = _load_cfg(config)
    tts = build_tts(cfg.tts)
    with console.status("Carregando XTTS..."):
        tts.load()
    names = tts.list_speakers()
    if not names:
        console.print("[yellow]Nenhuma voz embutida encontrada neste modelo.[/]")
        return

    if only:
        wanted = {n.strip().lower() for n in only.split(",")}
        names = [n for n in names if any(w in n.lower() for w in wanted)]

    if not gallery:
        console.print(f"[bold]{len(names)} vozes embutidas:[/]")
        for n in names:
            console.print(f"  • {n}")
        console.print("\nGere amostras com: [cyan]babel voices --gallery[/]")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for n in names:
        tts.set_speaker(n)
        tr = Translation(text=text, src_lang=lang, tgt_lang=lang, source_text=text,
                         start_ts=0.0, end_ts=0.0)
        speech = tts.synthesize(tr)
        safe = n.replace(" ", "_")
        _write_wav(out_dir / f"{safe}.wav", speech.samples, speech.sample_rate)
        console.print(f"[green]✓[/] {n}")
    console.print(f"\nAmostras em [bold]{out_dir}[/] — ouça e escolha a sua.")


@app.command()
def record(
    out: Path = typer.Option(Path("voices/minha_voz.wav"), "--out", "-o"),
    seconds: float = typer.Option(12.0, "--seconds", "-s", help="Duração da gravação"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Grava um sample da sua voz para clonagem (10-15s de fala limpa)."""
    from babel.core.audio_io import record_sample, save_wav

    cfg = _load_cfg(config)
    console.print(
        f"[bold]Vou gravar {seconds:.0f}s.[/] Fale de forma natural, frases completas, "
        "sem ruído de fundo.\nPressione Enter para começar..."
    )
    typer.prompt("", default="", show_default=False, prompt_suffix="")
    with console.status("[red]● Gravando...[/]"):
        samples = record_sample(seconds=seconds, device=cfg.audio.input_device)
    save_wav(out, samples, 22050)
    console.print(f"[green]✓[/] Voz salva em {out} — use com: babel say \"...\" -v {out}")


@app.command()
def listen(config: Optional[Path] = typer.Option(None, "--config", "-c")) -> None:
    """Transcreve fala do microfone em texto, ao vivo (Ctrl+C para parar)."""
    from babel.asr import build_asr
    from babel.core.mic import stream_utterances

    cfg = _load_cfg(config)
    asr = build_asr(cfg.asr)
    with console.status("Carregando ASR..."):
        asr.load()

    console.print("[green]🎤 Escutando...[/] (Ctrl+C para parar)")
    try:
        for utt in stream_utterances(device=cfg.audio.input_device):
            t = asr.transcribe(utt)
            if t.text:
                console.print(f"[dim]\\[{t.lang}][/] {t.text}")
    except KeyboardInterrupt:
        console.print("\n[yellow]Parado.[/]")


@app.command()
def run(
    voice: Optional[Path] = typer.Option(None, "--voice", "-v"),
    speaker: Optional[str] = typer.Option(None, "--speaker", "-s", help="Voz embutida (ver babel voices)"),
    target: Optional[str] = typer.Option(None, "--target", "-t"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Pipeline ao vivo: fala -> tradução -> voz (Ctrl+C para parar)."""
    from babel.asr import build_asr
    from babel.core.audio_io import StreamPlayer
    from babel.core.mic import stream_utterances
    from babel.core.pipeline import Pipeline, Stages
    from babel.mt import build_mt
    from babel.tts import build_tts

    cfg = _load_cfg(config)
    if voice:
        cfg.tts.voice_reference = voice
    if speaker:
        cfg.tts.speaker = speaker
    if target:
        cfg.pipeline.target_language = target

    asr, mt, tts = build_asr(cfg.asr), build_mt(cfg.mt), build_tts(cfg.tts)
    with console.status("Carregando os 3 modelos (ASR + tradução + TTS)..."):
        asr.load()
        mt.load()
        tts.load()  # já aplica speaker/voice_reference da config (precedência tratada)

    if not tts.has_voice:
        console.print(
            "[red]Nenhuma voz definida.[/] Use --speaker NOME (ver babel voices), "
            "-v sample.wav, ou defina no config."
        )
        raise typer.Exit(1)

    player = StreamPlayer(device=cfg.audio.output_device)

    def on_speech(chunk) -> None:
        t = chunk.metadata.get("timings")
        if t:  # primeiro chunk da frase: mostra texto + latências
            console.print(f"[cyan]→[/] {chunk.text}")
            console.print(
                f"[dim]⏱  ASR {t['asr']:.2f}s · trad {t['mt']:.2f}s · "
                f"TTS {t['tts']:.2f}s · total {t['total']:.2f}s[/]"
            )
        player.feed(chunk.samples, chunk.sample_rate)

    voice_label = cfg.tts.speaker or "voz clonada"
    out_label = cfg.audio.output_device or "saída padrão"
    pipe = Pipeline(Stages(asr=asr, mt=mt, tts=tts), cfg, on_speech=on_speech)
    pipe.start()
    console.print(
        f"[green]🔴 Ao vivo![/] Traduzindo para [bold]{cfg.pipeline.target_language}[/] "
        f"· voz: [bold]{voice_label}[/] · saída: [bold]{out_label}[/]  (Ctrl+C para parar)"
    )
    try:
        for utt in stream_utterances(device=cfg.audio.input_device):
            pipe.feed(utt)
    except KeyboardInterrupt:
        console.print("\n[yellow]Encerrando...[/]")
    finally:
        pipe.stop()
        player.close()


@app.command()
def meeting(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Modo reunião bidirecional: você fala (PT→EN p/ o Teams) e ouve a outra
    pessoa traduzida (EN→PT, áudio + legenda). Ctrl+C para parar."""
    from babel.asr import build_asr
    from babel.core.meeting import MeetingEngine
    from babel.core.pipeline import Stages
    from babel.mt import build_mt
    from babel.tts import build_tts

    cfg = _load_cfg(config)
    m = cfg.meeting

    asr, mt, tts = build_asr(cfg.asr), build_mt(cfg.mt), build_tts(cfg.tts)
    with console.status("Carregando modelos (ASR + tradução + TTS)..."):
        asr.load()
        mt.load()
        tts.load()

    show_in_caption = m.incoming_mode in ("caption", "audio_caption")

    def on_caption(direction: str, source: str, translated: str, timings: dict) -> None:
        if direction == "out":
            console.print(f"[cyan]🗣️  você[/] [dim]({source})[/] → [bold]{translated}[/]")
        elif show_in_caption:
            console.print(f"[magenta]👤 outra[/] [dim]({source})[/] → [bold]{translated}[/]")

    def on_toggle(active: bool) -> None:
        if active:
            console.print("[green]●[/] [bold]TRADUÇÃO LIGADA[/] — falando/ouvindo traduzido")
        else:
            console.print("[yellow]○[/] [bold]ORIGINAL[/] — sua voz e o áudio original passam direto")

    engine = MeetingEngine(
        cfg, Stages(asr=asr, mt=mt, tts=tts), on_caption=on_caption, on_toggle=on_toggle
    )
    engine.start()
    hk = m.hotkey.replace("<", "").replace(">", "").upper()
    console.print(
        f"[green]🔴 Reunião ao vivo![/]\n"
        f"  você  → traduz p/ [bold]{cfg.pipeline.target_language}[/] na voz "
        f"[bold]{cfg.tts.speaker or 'clonada'}[/] → [bold]{cfg.audio.output_device or 'saída padrão'}[/]\n"
        f"  outra → ouve em [bold]{m.peer_language}[/], traduz p/ [bold]{m.my_language}[/] "
        f"(modo: {m.incoming_mode}) na voz [bold]{m.peer_voice}[/]\n"
        f"  [bold]{hk}[/] = hot swap (tradução ⇄ original)   ·   Ctrl+C = sair"
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        console.print("\n[yellow]Encerrando reunião...[/]")
    finally:
        engine.stop()


@app.command()
def web(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port", "-p"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
) -> None:
    """Inicia a Web UI — painel ao vivo do pipeline no navegador."""
    import uvicorn

    from babel.web.server import create_app

    cfg = _load_cfg(config)
    application = create_app(cfg)
    console.print(f"[green]🗼 Babel Web[/] em [bold]http://{host}:{port}[/]  (Ctrl+C para parar)")
    uvicorn.run(application, host=host, port=port, log_level="warning")


def _write_wav(path: Path, samples, sample_rate: int) -> None:
    try:
        import soundfile as sf

        sf.write(str(path), samples, sample_rate)
    except ImportError:
        console.print("[red]soundfile não instalado.[/] Instale com: pip install 'babel-rt[tts]'")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
