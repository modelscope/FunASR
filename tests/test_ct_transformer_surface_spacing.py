"""CTTransformer with a jieba dictionary must keep the spacing of ASCII words."""

import tempfile

import jieba
import pytest
import torch

from funasr.models.ct_transformer.model import CTTransformer
from funasr.models.ct_transformer.utils import align_words_to_text, split_words

PUNC_LIST = ["<unk>", "_", "，", "。", "？", "、"]


@pytest.fixture(scope="module")
def segmenter():
    tokenizer = jieba.Tokenizer()
    with tempfile.TemporaryDirectory() as directory:
        tokenizer.tmp_dir = directory
        tokenizer.initialize()
        # Entries from the jieba_usr_dict of the ModelScope ct-punc model.
        tokenizer.add_word("202", 1000000)
        tokenizer.add_word("阿q", 1000000)
        yield tokenizer


def _punctuate(text, segmenter, period_after=()):
    """Run the real inference loop with a period after the given token indexes."""
    model = CTTransformer.__new__(CTTransformer)
    torch.nn.Module.__init__(model)
    model.punc_list = PUNC_LIST
    model.sentence_end_id = 3
    model.jieba_usr_dict = segmenter
    # Token IDs are positions, so predictions survive the sentence cache.
    words = split_words(text, jieba_usr_dict=segmenter)

    class PositionTokenizer:
        def encode(self, tokens):
            assert tokens == words
            return list(range(len(tokens)))

    def punc_forward(text, text_lengths, **kwargs):
        ids = [3 if int(index) in period_after else 1 for index in text[0]]
        return torch.nn.functional.one_hot(torch.tensor([ids]), len(PUNC_LIST)).float(), None

    model.punc_forward = punc_forward
    results, _ = model.inference([text], key=["utt"], tokenizer=PositionTokenizer(), device="cpu")
    assert len(results[0]["punc_array"]) >= len(words)
    return results[0]["text"].strip()


@pytest.mark.parametrize(
    "text, expected",
    [
        ("今天是2023年12月25日", "今天是2023年12月25日。"),
        ("in 2023 we moved", "In 2023 we moved."),
        ("call 555 1234 now", "Call 555 1234 now."),
        ("打开 mp3 mp4 文件", "打开mp3 mp4文件。"),
        ("version 3.11 of covid-19", "Version 3.11 of covid-19."),
        ("2 0 2 3 年", "2023年。"),
        ("增 长 3 . 5 个 点", "增长3.5个点。"),
        ("今 天 开 会", "今天开会。"),
        ("happy new year 明年见", "Happy new year明年见。"),
        ("看 阿q now", "看阿q now."),
    ],
)
def test_ascii_spacing_follows_the_input(segmenter, text, expected):
    assert _punctuate(text, segmenter) == expected


def test_spacing_survives_the_sentence_cache(segmenter):
    text = " ".join(["in 2023 we call 555 1234"] * 20)
    words = split_words(text, jieba_usr_dict=segmenter)
    ends = [i for i, word in enumerate(words) if word == "we"][::3]

    result = _punctuate(text, segmenter, period_after=ends)

    assert result.count(".") == len(ends) + 1
    assert result.replace(".", "").lower() == text


def test_mark_inside_a_number_keeps_its_space(segmenter):
    """Without the space, "199." and "9" would read as the number 199.9."""
    segmenter.add_word("199", 1000000)
    assert split_words("价格是1999元", jieba_usr_dict=segmenter) == ["价格", "是", "199", "9", "元"]
    assert _punctuate("价格是1999元", segmenter, period_after=[2]) == "价格是199. 9元。"


def test_words_that_do_not_match_the_text_are_not_aligned():
    assert align_words_to_text("a b", ["a", "c"]) is None
    assert align_words_to_text("a b", ["a"]) is None


def test_output_without_a_dictionary_is_unchanged():
    assert _punctuate("covid-19 555 1234 今 天", None) == "Covid-19 555 1234今天。"


@pytest.mark.parametrize("dictionary", [True, False])
@pytest.mark.parametrize(
    "text, period_after, expected",
    [
        ("NBA 季后赛", (), "NBA季后赛。"),
        ("iPhone 很贵", (), "iPhone很贵。"),
        ("we use OpenAI GPT and iOS", (2, 4), "We use OpenAI. GPT and. iOS."),
        ("hello world how are you", (1,), "Hello world. How are you."),
    ],
)
def test_sentence_start_keeps_the_capitals_of_a_word(
    segmenter, dictionary, text, period_after, expected
):
    assert _punctuate(text, segmenter if dictionary else None, period_after) == expected
