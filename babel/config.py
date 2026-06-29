"""Configuração declarativa do Babel.

Carregada de YAML e validada com Pydantic. Tudo que o usuário precisa ajustar
(modelos, idiomas, dispositivo, precisão) vive aqui — sem mexer em código.

Precedência: configs/local.yaml  >  caminho explícito  >  configs/default.yaml
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

Device = Literal["cuda", "cpu"]
Precision = Literal["float16", "int8", "int8_float16", "float32"]

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


class ASRConfig(BaseModel):
    backend: str = "faster_whisper"
    model: str = "distil-large-v3"
    device: Device = "cuda"
    precision: Precision = "int8_float16"
    # None = detecção automática de idioma.
    language: Optional[str] = None


class MTConfig(BaseModel):
    # "nllb" (rápido) ou "llm" (natural). Trocável sem tocar em código.
    backend: str = "nllb"
    model: str = "facebook/nllb-200-distilled-600M"
    device: Device = "cuda"
    precision: Precision = "int8"

    # --- Opções do backend "llm" (GGUF via llama.cpp) ---
    # Repo e arquivo GGUF a baixar.
    llm_repo: str = "bartowski/gemma-2-2b-it-GGUF"
    llm_file: str = "gemma-2-2b-it-Q5_K_M.gguf"
    # Diretório local para o GGUF (aponte para um drive com espaço).
    llm_dir: Optional[Path] = None
    # Camadas a descarregar na GPU (-1 = todas). Janela de contexto.
    n_gpu_layers: int = -1
    n_ctx: int = 2048
    # Temperatura da geração (baixa = tradução mais fiel).
    temperature: float = 0.3


class TTSConfig(BaseModel):
    backend: str = "xtts"
    model: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    # Repo HuggingFace dos pesos (usado para baixar direto, controlando o destino).
    hf_repo: str = "coqui/XTTS-v2"
    # Diretório local dos pesos. Se None, usa o cache padrão da lib (pode cair no
    # disco do sistema). Aponte para um drive com espaço em máquinas com C: cheio.
    model_dir: Optional[Path] = None
    device: Device = "cuda"
    # Caminho para o sample de voz a clonar (~6-15s de fala limpa).
    voice_reference: Optional[Path] = None
    # Voz de estúdio embutida do XTTS (ex: "Damien Black"). Se definida, tem
    # precedência sobre voice_reference. Liste com `babel voices`.
    speaker: Optional[str] = None
    # Usa síntese em streaming (menor latência até o 1º som).
    streaming: bool = True

    # --- Qualidade da clonagem/geração do XTTS ---
    # Quantos segundos da referência usar no condicionamento (default da lib é só
    # 6s!). Mais = clonagem mais rica e menos robótica.
    gpt_cond_len: int = 30
    # Normaliza o volume da referência (ajuda consistência).
    sound_norm_refs: bool = True
    # Temperatura: maior = prosódia mais expressiva/variada (menos robótico).
    temperature: float = 0.75
    repetition_penalty: float = 2.0
    length_penalty: float = 1.0
    top_k: int = 50
    top_p: float = 0.85
    speed: float = 1.0
    # Divide o texto em frases para prosódia mais natural em textos longos.
    enable_text_splitting: bool = True

    # --- Opções do backend "f5" (F5-TTS) ---
    # Preset do modelo. O base cobre EN/ZH; PT/ES/FR/IT exigem checkpoint próprio.
    f5_model: str = "F5TTS_v1_Base"
    f5_ckpt: Optional[Path] = None  # checkpoint custom (ex: fine-tune PT-BR)
    f5_vocab: Optional[Path] = None  # vocab do checkpoint custom


class VRAMConfig(BaseModel):
    """Política de gerenciamento de memória de vídeo.

    Em GPUs de 8GB (ex: 4060 Laptop), descarregar estágios ociosos evita OOM
    quando se usa o modo LLM. `budget_mb` é só informativo/para avisos.
    """

    budget_mb: int = 7000
    # Descarrega o modelo de um estágio quando ele fica ocioso por N segundos.
    # 0 = nunca descarregar (mais rápido, usa mais VRAM).
    unload_idle_after: float = 0.0


class AudioConfig(BaseModel):
    """Roteamento de áudio. Dispositivos por índice (int) ou trecho do nome (str).

    Use `babel devices` para listar. Exemplos típicos para reunião:
      input_device: "Logi C270"           # seu microfone
      output_device: "CABLE Input"         # cabo virtual -> vira "mic" no Teams
    None = dispositivo padrão do sistema.
    """

    # Índice (int, preciso) ou trecho do nome (str). Índice evita ambiguidade
    # quando o mesmo aparelho aparece em várias APIs do Windows.
    input_device: Optional[int | str] = None
    output_device: Optional[int | str] = None


IncomingMode = Literal["audio_caption", "caption", "audio"]


class MeetingConfig(BaseModel):
    """Modo reunião — tradução bidirecional simultânea.

    Saída (você fala): usa pipeline.target_language, tts.speaker e
    audio.output_device (o cabo virtual que vira microfone no Teams).

    Entrada (a outra pessoa fala): capturada por loopback do seu fone.
    """

    # Idioma que a outra pessoa fala (origem da tradução de entrada).
    peer_language: str = "en"
    # Seu idioma (destino da tradução de entrada).
    my_language: str = "pt"
    # Dispositivo de SAÍDA a capturar via loopback (seu fone). None = padrão.
    monitor_device: Optional[int | str] = None
    # O que fazer com a fala traduzida da outra pessoa.
    incoming_mode: IncomingMode = "audio_caption"
    # Voz embutida para falar a tradução da outra pessoa (timbre distinto do seu).
    peer_voice: str = "Ana Florence"
    # Atalho global para alternar tradução on/off (hot swap). Formato pynput.
    hotkey: str = "<f8>"
    # Começa traduzindo (True) ou no áudio original/passthrough (False)?
    start_translating: bool = True


class PipelineConfig(BaseModel):
    # Idioma de destino padrão (ISO).
    target_language: str = "en"
    # Tamanho máximo das filas entre estágios (controle de backpressure).
    queue_size: int = 8


class BabelConfig(BaseModel):
    asr: ASRConfig = Field(default_factory=ASRConfig)
    mt: MTConfig = Field(default_factory=MTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    meeting: MeetingConfig = Field(default_factory=MeetingConfig)
    vram: VRAMConfig = Field(default_factory=VRAMConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "BabelConfig":
        """Carrega config com merge raso sobre os defaults."""
        data: dict = {}

        default_file = CONFIG_DIR / "default.yaml"
        if default_file.exists():
            data = _read_yaml(default_file)

        chosen = path or (CONFIG_DIR / "local.yaml")
        if chosen and Path(chosen).exists():
            _deep_merge(data, _read_yaml(Path(chosen)))

        return cls.model_validate(data)


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge recursivo de `override` sobre `base`, in-place."""
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base
