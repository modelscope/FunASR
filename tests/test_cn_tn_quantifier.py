import importlib.util
from pathlib import Path

import pytest


module_path = (
    Path(__file__).parents[1] / "funasr" / "models" / "fun_asr_nano" / "tools" / "cn_tn.py"
)
spec = importlib.util.spec_from_file_location("cn_tn", module_path)
cn_tn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cn_tn)


def test_quantifier_does_not_replace_digits_in_an_earlier_number():
    assert cn_tn.normalize_nsw("100和1个") == "一百和一个"


def test_simple_quantifier():
    assert cn_tn.normalize_nsw("拿3个") == "拿三个"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("他是00后", "他是零零后"),
        ("特工007", "特工零零七"),
        ("区号010", "区号零一零"),
        ("拨打000", "拨打零零零"),
    ],
)
def test_leading_zeros_are_read_digit_by_digit(text, expected):
    assert cn_tn.normalize_nsw(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("比分0比100", "比分零比一百"),
        ("共105人", "共一百零五人"),
        ("0.05克", "零点零五克"),
        ("在2024年", "在二零二四年"),
    ],
)
def test_other_zeros_are_unchanged(text, expected):
    assert cn_tn.normalize_nsw(text) == expected


CN_TN = [
    "funasr/models/fun_asr_nano/tools/cn_tn.py",
    "examples/industrial_data_pretraining/fun_asr_nano/tools/cn_tn.py",
]
TEXTNORM_ZH = [
    "examples/aishell/paraformer/utils/textnorm_zh.py",
    "examples/aishell/e_paraformer/utils/textnorm_zh.py",
]


def load_copy(path):
    spec = importlib.util.spec_from_file_location("copy", Path(__file__).parents[1] / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", CN_TN + TEXTNORM_ZH)
def test_all_copies_read_leading_zeros_digit_by_digit(path):
    num2chn = load_copy(path).num2chn
    assert num2chn("00") == "零零"
    assert num2chn("007") == "零零七"
    assert num2chn("010") == "零一零"
    assert num2chn("100") == "一百"


@pytest.mark.parametrize("path", CN_TN)
def test_separate_zeros_after_a_number(path):
    # whisper-normalizer 0.1.9 makes these texts from 10:00开会, “99.00元” and 以1:00.35的成绩夺冠.
    normalize_nsw = load_copy(path).normalize_nsw
    assert normalize_nsw("10 00开会") == "十 开会"
    assert normalize_nsw("99 00元") == "九十九 元"
    assert normalize_nsw("以1 00.35的成绩夺冠") == "以一 零零点三五的成绩夺冠"
