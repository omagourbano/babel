"""Testes do mapeamento de idiomas ISO -> FLORES (NLLB)."""

import pytest

from babel.mt.langs import to_flores


def test_known_langs():
    assert to_flores("pt") == "por_Latn"
    assert to_flores("en") == "eng_Latn"
    assert to_flores("es") == "spa_Latn"
    assert to_flores("fr") == "fra_Latn"
    assert to_flores("it") == "ita_Latn"


def test_unknown_lang_raises():
    with pytest.raises(KeyError):
        to_flores("xx")
