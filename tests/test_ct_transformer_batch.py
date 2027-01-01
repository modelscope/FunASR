"""Offline punctuation batches keep one independent result per text."""

from unittest.mock import Mock

import pytest
import torch

from funasr.models.ct_transformer.model import CTTransformer


@pytest.fixture
def punctuator():
    model = CTTransformer.__new__(CTTransformer)
    torch.nn.Module.__init__(model)
    model.jieba_usr_dict = None
    model.punc_list = ["<unk>", "_", "，", "。", "？", "、"]
    model.sentence_end_id = 3

    def forward(text, text_lengths):
        # No predicted punctuation. Each input must get its own final period.
        logits = torch.zeros(1, text.shape[1], len(model.punc_list))
        logits[:, :, 1] = 1
        return logits, None

    model.punc_forward = Mock(side_effect=forward)
    return model


def run(model, texts, keys=None):
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda words: list(range(len(words)))
    rows, _ = model.inference(texts, key=keys, device="cpu", tokenizer=tokenizer, split_size=3)
    return rows


def test_batch_matches_separate_calls(punctuator):
    texts = ["明天上午九点在滨海新区见", "  ", "bring the FunASR demo", "", "开会"]
    keys = ["a", "b", "c", "d", "e"]
    rows = run(punctuator, texts, keys)
    assert [r["key"] for r in rows] == keys
    for text, row in zip(texts, rows):
        expected = run(punctuator, [text], ["single"])[0]
        assert row["text"] == expected["text"]
        if text.strip():
            assert torch.equal(row["punc_array"], expected["punc_array"])
        else:
            assert row["punc_array"] is None


def test_single_string_is_one_text(punctuator):
    (row,) = run(punctuator, "你好", "greeting")
    assert row["text"] == "你好。"
    assert row["key"] == "greeting"


def test_unkeyed_texts(punctuator):
    rows = run(punctuator, ["你好", "再见"])
    assert [r["key"] for r in rows] == ["", ""]
    assert [r["text"] for r in rows] == ["你好。", "再见。"]


@pytest.mark.parametrize("keys", [["a"], ["a", "b", "c"]])
def test_mismatched_keys_fail_before_inference(punctuator, keys):
    with pytest.raises(ValueError, match="key"):
        run(punctuator, ["你好", "再见"], keys)
    punctuator.punc_forward.assert_not_called()


@pytest.mark.parametrize("size", [1, 2, 8])
def test_auto_model_pairs_keys_before_batching(punctuator, size):
    from funasr import AutoModel

    auto = AutoModel.__new__(AutoModel)
    auto.kwargs = {"model": "CTTransformer", "disable_pbar": True, "device": "cpu"}
    auto.vad_model = auto.punc_model = None
    auto.model = punctuator
    punctuator.register_parameter("dummy", torch.nn.Parameter(torch.zeros(1)))
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda words: list(range(len(words)))
    texts = ["你好", "", "再见"]
    for bad in (["first"], ["first", None, "last"]):
        with pytest.raises(ValueError, match="key"):
            auto.generate(input=texts, key=bad, batch_size=size, tokenizer=tokenizer)
    punctuator.punc_forward.assert_not_called()
    rows = auto.generate(
        input=texts, key=("first", "middle", "last"), batch_size=size, tokenizer=tokenizer
    )
    assert [(r["key"], r["text"]) for r in rows] == [
        ("first", "你好。"), ("middle", ""), ("last", "再见。")
    ]
