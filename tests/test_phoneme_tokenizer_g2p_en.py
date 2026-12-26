"""Requires g2p-en and local NLTK data for cmudict and the English POS tagger."""

import nltk
import pytest

from funasr.tokenizer.phoneme_tokenizer import PhonemeTokenizer


@pytest.mark.parametrize("mode", ["g2p_en", "g2p_en_no_space"])
def test_english_word_separator(mode):
    # g2p-en tries to download these archives at import time if they are missing.
    nltk.data.find("corpora/cmudict.zip")
    nltk.data.find("taggers/averaged_perceptron_tagger.zip")

    tokens = PhonemeTokenizer(g2p_type=mode).text2tokens("The Simpsons")
    separator = [" "] if mode == "g2p_en" else []
    assert tokens == ["DH", "AH0", *separator, "S", "IH1", "M", "P", "S", "AH0", "N", "Z"]
