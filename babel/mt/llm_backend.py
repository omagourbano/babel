"""Backend de tradução por LLM (modo natural), via llama.cpp / GGUF.

Um LLM pequeno quantizado (padrão: Gemma-2-2B it) traduz com mais naturalidade
que o NLLB — lida melhor com tom, registro, gírias e idiomatismos. Roda 100%
offline na GPU via llama-cpp-python.

Substitui o NLLB no mesmo slot do pipeline: basta `mt.backend: llm` no config.
"""

from __future__ import annotations

from pathlib import Path

from babel.config import MTConfig
from babel.core.types import Transcript, Translation
from babel.mt.base import MTBackend

# Nomes por extenso para instruir o LLM (ISO 639-1 -> nome em inglês).
LANG_NAMES: dict[str, str] = {
    "pt": "Portuguese",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "de": "German",
    "nl": "Dutch",
    "pl": "Polish",
    "ru": "Russian",
    "tr": "Turkish",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ar": "Arabic",
}


def _lang_name(iso: str) -> str:
    return LANG_NAMES.get(iso, iso)


class LLMTranslator(MTBackend):
    name = "llm"

    def __init__(self, cfg: MTConfig) -> None:
        self.cfg = cfg
        self._loaded = False
        self._llm = None

    def load(self) -> None:
        if self._loaded:
            return
        from llama_cpp import Llama

        gguf = self._resolve_gguf()
        self._llm = Llama(
            model_path=str(gguf),
            n_gpu_layers=self.cfg.n_gpu_layers,
            n_ctx=self.cfg.n_ctx,
            verbose=False,
        )
        self._loaded = True

    def unload(self) -> None:
        if not self._loaded:
            return
        self._llm = None
        self._loaded = False

    def _resolve_gguf(self) -> Path:
        """Garante o arquivo GGUF localmente, baixando do HuggingFace se preciso."""
        from huggingface_hub import hf_hub_download

        target_dir = Path(self.cfg.llm_dir) if self.cfg.llm_dir else None
        if target_dir:
            local = target_dir / self.cfg.llm_file
            if local.exists():
                return local

        path = hf_hub_download(
            repo_id=self.cfg.llm_repo,
            filename=self.cfg.llm_file,
            local_dir=str(target_dir) if target_dir else None,
        )
        return Path(path)

    def translate(self, transcript: Transcript, tgt_lang: str) -> Translation:
        if not self._loaded:
            self.load()

        src = _lang_name(transcript.lang)
        tgt = _lang_name(tgt_lang)

        system = (
            f"You are a professional translator. Translate the user's text from {src} "
            f"to {tgt}. Produce a natural, fluent, idiomatic translation that preserves "
            f"the tone and register of the original. Output ONLY the translation, with no "
            f"quotes, notes, or explanations."
        )
        # Gemma não tem papel "system" separado — embutimos a instrução no turno do usuário.
        prompt = f"{system}\n\nText:\n{transcript.text}"

        result = self._llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=self.cfg.temperature,
            max_tokens=512,
        )
        text = result["choices"][0]["message"]["content"].strip()

        return Translation(
            text=text,
            src_lang=transcript.lang,
            tgt_lang=tgt_lang,
            source_text=transcript.text,
            start_ts=transcript.start_ts,
            end_ts=transcript.end_ts,
        )
