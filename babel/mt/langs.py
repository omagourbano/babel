"""Mapeamento de códigos ISO 639-1 para os códigos FLORES-200 do NLLB.

O NLLB identifica idiomas por código FLORES (ex: "por_Latn"). O resto do Babel
usa ISO simples (ex: "pt"). Este módulo faz a ponte.
"""

from __future__ import annotations

# Idiomas do projeto + alguns comuns. Expanda conforme necessário.
ISO_TO_FLORES: dict[str, str] = {
    "pt": "por_Latn",
    "en": "eng_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "it": "ita_Latn",
    "de": "deu_Latn",
    "nl": "nld_Latn",
    "pl": "pol_Latn",
    "ru": "rus_Cyrl",
    "tr": "tur_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "zh": "zho_Hans",
    "ar": "arb_Arab",
}


def to_flores(iso: str) -> str:
    """Converte ISO 639-1 -> FLORES-200. Lança KeyError se desconhecido."""
    try:
        return ISO_TO_FLORES[iso]
    except KeyError as e:
        raise KeyError(
            f"Idioma {iso!r} não mapeado para NLLB. Suportados: {sorted(ISO_TO_FLORES)}"
        ) from e
