"""``hotword`` given as a list for SeACo-Paraformer and Contextual Paraformer.

``AutoModel.generate`` documents ``hotword`` as a string or a list, but
``generate_hotwords_list`` passed a list straight to ``os.path.exists``, which
raised ``TypeError``. Each list item is now one hotword, as each line of a
hotword file is.
"""

import os
import types

import pytest

from funasr.models.contextual_paraformer.model import ContextualParaformer
from funasr.models.seaco_paraformer.model import SeacoParaformer

SOS = 1
VOCAB = {"<unk>": 0, "<s>": SOS, "阿": 2, "里": 3, "巴": 4, "云": 5}


class _Tokenizer:
    def tokens2ids(self, tokens):
        return [VOCAB.get(t, VOCAB["<unk>"]) for t in tokens]


@pytest.fixture(autouse=True)
def _fresh_seg_dict_cache():
    from funasr.models.seaco_paraformer import model as seaco_model

    seaco_model.load_seg_dict.cache_clear()
    yield
    seaco_model.load_seg_dict.cache_clear()


def _generate(model_cls, tmp_path, hotwords):
    (tmp_path / "seg_dict").write_text("阿 阿\n里 里\n巴 巴\n云 云\n", encoding="utf-8")
    frontend = types.SimpleNamespace(cmvn_file=os.path.join(str(tmp_path), "am.mvn"))
    return model_cls.generate_hotwords_list(
        types.SimpleNamespace(sos=SOS), hotwords, tokenizer=_Tokenizer(), frontend=frontend
    )


@pytest.mark.parametrize("model_cls", [SeacoParaformer, ContextualParaformer])
@pytest.mark.parametrize("container", [list, tuple])
def test_hotword_list_matches_hotword_string(model_cls, container, tmp_path):
    expected = _generate(model_cls, tmp_path, "阿里巴巴 阿里云")

    assert _generate(model_cls, tmp_path, container(["阿里巴巴", "阿里云"])) == expected
    assert expected == [[2, 3, 4, 4], [2, 3, 5], [SOS]]


@pytest.mark.parametrize("model_cls", [SeacoParaformer, ContextualParaformer])
def test_blank_items_in_hotword_list_are_skipped(model_cls, tmp_path):
    assert _generate(model_cls, tmp_path, ["阿里云", "", "  "]) == [[2, 3, 5], [SOS]]
