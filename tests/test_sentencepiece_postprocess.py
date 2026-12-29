import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(
    params=[
        "funasr/utils/postprocess_utils.py",
        "runtime/python/onnxruntime/funasr_onnx/utils/postprocess_utils.py",
        "runtime/python/libtorch/funasr_torch/utils/postprocess_utils.py",
    ],
    ids=["funasr", "onnx", "torch"],
)
def sentence_postprocess(request):
    spec = importlib.util.spec_from_file_location(
        "_sentencepiece_postprocess", ROOT / request.param
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sentence_postprocess_sentencepiece


@pytest.mark.parametrize(
    "pieces, text, words",
    [
        (["<s>", "▁i", "▁agree", ".", "</s>"], "I agree.", ["I", "agree."]),
        (
            ["▁i", "'m", "▁here", "▁i", "'ve", "▁seen", "▁i", "'ll", "▁go"],
            "I'm here I've seen I'll go",
            ["I'm", "here", "I've", "seen", "I'll", "go"],
        ),
        (["▁insight", "▁inside"], "insight inside", ["insight", "inside"]),
    ],
    ids=["pronoun-with-punctuation", "split-contractions", "other-words"],
)
def test_sentencepiece_transcript_matches_word_casing(
    sentence_postprocess, pieces, text, words
):
    assert sentence_postprocess(pieces) == (text, words)
