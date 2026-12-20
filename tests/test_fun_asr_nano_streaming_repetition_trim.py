"""Check streaming and offline Nano cleanup against the same transcripts."""

import pytest

from funasr.models.fun_asr_nano.inference_vllm_pipeline import (
    _clean_text as pipeline_clean_text,
)
from funasr.models.fun_asr_nano.inference_vllm_streaming import (
    _clean_text as streaming_clean_text,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        (">ab" * 4, ""),
        (">abc" * 4, ""),
        (">你好世界" * 4, ""),
        ("正常文本" + ">重复片段" * 4 + "结尾", "正常文本结尾"),
        ("before" + ">abcdefgh" * 5 + "after", "beforeafter"),
        ("", ""),
        ("正常文本", "正常文本"),
        ("hello world", "hello world"),
        # The cleanup strips a leading > even below the repetition threshold.
        (">abc" * 3, "abc>abc>abc"),
        ("a>a>a>a", "a>a>a>a"),
        ("a>abcdefghi" * 4, "a>abcdefghi" * 4),
        ("我知道" * 4, "我知道" * 4),
        ("hello\x01world", "hello\x01world"),
        ("<|startofspeech|>你好", "你好"),
    ],
)
def test_repetition_cleanup(text, expected):
    assert streaming_clean_text(text) == expected
    assert pipeline_clean_text(text) == expected
