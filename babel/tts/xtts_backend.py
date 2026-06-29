"""Backend TTS baseado em XTTS-v2 (Coqui / fork idiap).

XTTS-v2 faz clonagem de voz **zero-shot**: a partir de ~6-15s de áudio de
referência ele extrai um embedding do locutor (`get_conditioning_latents`) que é
computado UMA vez e reutilizado em toda síntese. Ou seja: clonar não custa
performance por frase — exatamente o objetivo do projeto.

Estratégia: usamos a API de alto nível `TTS(...)` só para baixar/carregar os
pesos, e então acessamos o modelo `Xtts` por baixo para ter acesso ao
`inference_stream` (síntese em streaming, menor latência até o 1º som).

Saída: 24 kHz mono float32.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from babel.config import TTSConfig
from babel.core.types import SpeechChunk, Translation
from babel.tts.base import TTSBackend

# XTTS-v2 emite áudio a 24 kHz.
XTTS_SAMPLE_RATE = 24000

# Vozes de estúdio embutidas do XTTS-v2 (estáticas) — para listar na UI sem
# precisar carregar o modelo. Confirmadas em runtime por list_speakers().
XTTS_SPEAKERS = (
    "Aaron Dreschner", "Abrahan Mack", "Adde Michal", "Alexandra Hisakawa",
    "Alison Dietlinde", "Alma María", "Ana Florence", "Andrew Chipper",
    "Annmarie Nele", "Asya Anara", "Badr Odhiambo", "Baldur Sanjin",
    "Barbora MacLean", "Brenda Stern", "Camilla Holmström", "Chandra MacFarland",
    "Claribel Dervla", "Craig Gutsy", "Daisy Studious", "Damien Black",
    "Damjan Chapman", "Dionisio Schuyler", "Eugenio Mataracı", "Ferran Simen",
    "Filip Traverse", "Gilberto Mathias", "Gitta Nikolina", "Gracie Wise",
    "Henriette Usha", "Ige Behringer", "Ilkin Urbano", "Kazuhiko Atallah",
    "Kumar Dahl", "Lidiya Szekeres", "Lilya Stainthorpe", "Ludvig Milivoj",
    "Luis Moray", "Maja Ruoho", "Marcos Rudaski", "Narelle Moon", "Nova Hogarth",
    "Rosemary Okafor", "Royston Min", "Sofia Hellen", "Suad Qasim",
    "Szofi Granger", "Tammie Ema", "Tammy Grit", "Tanja Adelina",
    "Torcull Diarmuid", "Uta Obando", "Viktor Eka", "Viktor Menelaos",
    "Vjollca Johnnie", "Wulf Carlevaro", "Xavier Hayasaka", "Zacharie Aimilios",
    "Zofija Kendrick",
)

# Idiomas suportados pelo XTTS-v2 (subset relevante ao projeto + comuns).
_SUPPORTED = ("pt", "en", "es", "fr", "it", "de", "pl", "nl", "ru", "tr", "ar", "zh", "ja", "ko")


class XTTSBackend(TTSBackend):
    name = "xtts"
    supported_langs = _SUPPORTED

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self._loaded = False
        self._model = None  # instância Xtts (baixo nível)
        self._voice_ref: Path | None = None
        # Latentes do locutor, computados uma vez por voz.
        self._gpt_cond_latent = None
        self._speaker_embedding = None
        # Registro de vozes nomeadas (para troca instantânea entre direções).
        self._voices: dict[str, tuple] = {}

    # ------------------------------------------------------------- lifecycle

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        device = self.cfg.device if torch.cuda.is_available() else "cpu"
        model_dir = self._resolve_model_dir()

        # API de baixo nível: controla onde os pesos ficam (drive com espaço) e
        # expõe inference_stream para síntese em streaming.
        config = XttsConfig()
        config.load_json(str(model_dir / "config.json"))
        model = Xtts.init_from_config(config)
        model.load_checkpoint(config, checkpoint_dir=str(model_dir), eval=True, use_deepspeed=False)
        model.to(device)

        self._model = model
        self._device = device
        self._loaded = True

        # Precedência: voz embutida > arquivo de referência.
        if self.cfg.speaker:
            self.set_speaker(self.cfg.speaker)
        elif self.cfg.voice_reference:
            self.set_voice(self.cfg.voice_reference)

    def list_speakers(self) -> list[str]:
        """Nomes das vozes de estúdio embutidas no XTTS-v2."""
        if not self._loaded:
            self.load()
        mgr = getattr(self._model, "speaker_manager", None)
        if mgr is None or not getattr(mgr, "speakers", None):
            return []
        return sorted(mgr.speakers.keys())

    def set_speaker(self, name: str) -> None:
        """Usa uma voz embutida (latentes prontos, sem precisar de áudio)."""
        if not self._loaded:
            self.load()
        mgr = getattr(self._model, "speaker_manager", None)
        speakers = getattr(mgr, "speakers", {}) if mgr else {}
        if name not in speakers:
            raise ValueError(
                f"Voz embutida {name!r} não encontrada. Disponíveis: {sorted(speakers)[:5]}…"
            )
        data = speakers[name]
        self._gpt_cond_latent = data["gpt_cond_latent"]
        self._speaker_embedding = data["speaker_embedding"]
        self._voice_ref = name  # marca que há voz definida

    def _resolve_model_dir(self) -> Path:
        """Garante os pesos localmente, baixando do HuggingFace se preciso.

        Respeita `tts.model_dir` para direcionar o download a um drive com espaço.
        """
        from huggingface_hub import snapshot_download

        # Arquivos mínimos que o XTTS-v2 precisa.
        needed = ("config.json", "model.pth", "vocab.json")

        target = Path(self.cfg.model_dir) if self.cfg.model_dir else None
        if target and all((target / f).exists() for f in needed):
            return target

        # Só o necessário para inferência (dvae.pth/mel_stats são de treino).
        local = snapshot_download(
            repo_id=self.cfg.hf_repo,
            local_dir=str(target) if target else None,
            allow_patterns=["config.json", "vocab.json", "model.pth", "speakers_xtts.pth"],
        )
        return Path(local)

    def unload(self) -> None:
        if not self._loaded:
            return
        import torch

        self._model = None
        self._gpt_cond_latent = None
        self._speaker_embedding = None
        self._loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ----------------------------------------------------------------- voice

    def set_voice(self, reference_audio: Path) -> None:
        """Computa e cacheia os latentes do locutor (custo único)."""
        if not self._loaded:
            self.load()
        ref = Path(reference_audio)
        if not ref.exists():
            raise FileNotFoundError(f"Áudio de referência não encontrado: {ref}")

        # Usa mais da referência (default da lib é só 6s) -> clonagem mais rica.
        self._gpt_cond_latent, self._speaker_embedding = self._model.get_conditioning_latents(
            audio_path=[str(ref)],
            gpt_cond_len=self.cfg.gpt_cond_len,
            max_ref_length=max(self.cfg.gpt_cond_len, 30),
            sound_norm_refs=self.cfg.sound_norm_refs,
        )
        self._voice_ref = ref

    # ------------------------------------------------------------- synthesis

    def _check_lang(self, lang: str) -> str:
        if lang not in self.supported_langs:
            raise ValueError(
                f"Idioma {lang!r} não suportado pelo XTTS. Suportados: {self.supported_langs}"
            )
        return lang

    def _ensure_voice(self) -> None:
        if self._speaker_embedding is None:
            raise RuntimeError(
                "Nenhuma voz definida. Chame set_voice(sample.wav) ou configure "
                "tts.voice_reference no YAML."
            )

    def _gen_kwargs(self) -> dict:
        """Parâmetros de geração (prosódia/naturalidade) vindos da config."""
        return {
            "temperature": self.cfg.temperature,
            "repetition_penalty": self.cfg.repetition_penalty,
            "length_penalty": self.cfg.length_penalty,
            "top_k": self.cfg.top_k,
            "top_p": self.cfg.top_p,
            "speed": self.cfg.speed,
            "enable_text_splitting": self.cfg.enable_text_splitting,
        }

    def prepare_voice(self, key: str, *, speaker: str | None = None, reference=None) -> None:
        """Pré-computa e cacheia os latentes de uma voz sob `key`.

        Use no modo reunião para ter duas vozes (ex: sua voz EN e a voz PT da
        outra pessoa) e alternar instantaneamente com `activate_voice`.
        """
        if not self._loaded:
            self.load()
        if speaker:
            mgr = getattr(self._model, "speaker_manager", None)
            speakers = getattr(mgr, "speakers", {}) if mgr else {}
            if speaker not in speakers:
                raise ValueError(f"Voz embutida {speaker!r} não encontrada.")
            data = speakers[speaker]
            self._voices[key] = (data["gpt_cond_latent"], data["speaker_embedding"])
        elif reference:
            ref = Path(reference)
            if not ref.exists():
                raise FileNotFoundError(f"Referência não encontrada: {ref}")
            self._voices[key] = self._model.get_conditioning_latents(
                audio_path=[str(ref)],
                gpt_cond_len=self.cfg.gpt_cond_len,
                max_ref_length=max(self.cfg.gpt_cond_len, 30),
                sound_norm_refs=self.cfg.sound_norm_refs,
            )
        else:
            raise ValueError("Informe speaker= ou reference=.")

    def activate_voice(self, key: str) -> None:
        """Torna ativa uma voz previamente preparada (troca instantânea)."""
        self._gpt_cond_latent, self._speaker_embedding = self._voices[key]
        self._voice_ref = key

    def synthesize(self, translation: Translation) -> SpeechChunk:
        """Sintetiza a tradução inteira de uma vez."""
        if not self._loaded:
            self.load()
        self._ensure_voice()
        lang = self._check_lang(translation.tgt_lang)

        t0 = time.monotonic()
        out = self._model.inference(
            text=translation.text,
            language=lang,
            gpt_cond_latent=self._gpt_cond_latent,
            speaker_embedding=self._speaker_embedding,
            **self._gen_kwargs(),
        )
        samples = np.asarray(out["wav"], dtype=np.float32)
        return SpeechChunk(
            samples=samples,
            sample_rate=XTTS_SAMPLE_RATE,
            text=translation.text,
            latency=time.monotonic() - t0,
        )

    def stream(self, translation: Translation):
        """Sintetiza em chunks via inference_stream (menor latência inicial)."""
        if not self._loaded:
            self.load()
        self._ensure_voice()
        lang = self._check_lang(translation.tgt_lang)

        t0 = time.monotonic()
        first = True
        chunks = self._model.inference_stream(
            text=translation.text,
            language=lang,
            gpt_cond_latent=self._gpt_cond_latent,
            speaker_embedding=self._speaker_embedding,
            **self._gen_kwargs(),
        )
        for chunk in chunks:
            # chunk é um tensor torch na GPU; trazemos para numpy float32.
            samples = chunk.detach().to("cpu").numpy().astype(np.float32).reshape(-1)
            yield SpeechChunk(
                samples=samples,
                sample_rate=XTTS_SAMPLE_RATE,
                text=translation.text,
                latency=(time.monotonic() - t0) if first else None,
            )
            first = False
