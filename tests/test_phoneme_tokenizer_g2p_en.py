"""Exercise English tokenization without fetching dictionaries during tests."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from funasr.tokenizer.phoneme_tokenizer import PhonemeTokenizer


@pytest.mark.parametrize("mode", ["g2p_en", "g2p_en_no_space"])
def test_english_converter_loads_once_on_first_use(mode, monkeypatch):
    converter = Mock(return_value=["G", "OW1", " ", "AW1", "T"])
    factory = Mock(return_value=converter)
    tokenizer = PhonemeTokenizer(g2p_type=mode)
    monkeypatch.setitem(sys.modules, "g2p_en", SimpleNamespace(G2p=factory))

    separator = [" "] if mode == "g2p_en" else []
    for _ in range(2):
        assert tokenizer.text2tokens("go out") == ["G", "OW1", *separator, "AW1", "T"]
    factory.assert_called_once_with()
    converter.assert_called_with("go out")


@pytest.mark.parametrize("mode", ["g2p_en", "g2p_en_no_space"])
def test_english_word_separator(mode):
    nltk = pytest.importorskip("nltk")
    # g2p-en may try to download data on import. Only run with local resources.
    try:
        nltk.data.find("corpora/cmudict.zip")
        nltk.data.find("taggers/averaged_perceptron_tagger.zip")
        nltk.pos_tag(["test"])
    except LookupError:
        pytest.skip("English NLTK dictionaries are unavailable")
    pytest.importorskip("g2p_en")

    tokens = PhonemeTokenizer(g2p_type=mode).text2tokens("The Simpsons")
    separator = [" "] if mode == "g2p_en" else []
    assert tokens == ["DH", "AH0", *separator, "S", "IH1", "M", "P", "S", "AH0", "N", "Z"]

