"""The same Nano request should produce the same instruction in each backend."""

import pytest

from funasr.models.fun_asr_nano.inference_vllm import FunASRNanoVLLM
from funasr.models.fun_asr_nano.inference_vllm_streaming import FunASRNanoStreamingVLLM
from funasr.models.fun_asr_nano.model import FunASRNano


@pytest.fixture(params=[FunASRNano, FunASRNanoVLLM, FunASRNanoStreamingVLLM])
def build_prompt(request):
    model = object.__new__(request.param)
    if request.param is FunASRNano:
        return model.get_prompt
    return model._build_prompt_text


@pytest.mark.parametrize("language", [None, "", "  ", "auto", " AUTO "])
def test_auto_matches_omitting_language(build_prompt, language):
    assert build_prompt([], language) == build_prompt([]) == "语音转写："


@pytest.mark.parametrize(
    "hint, name",
    [
        ("zh", "中文"),
        (" EN ", "英文"),
        ("ja", "日文"),
        ("ko", "韩文"),
        ("yue", "粤语"),
        ("ar", "阿拉伯语"),
        ("tl", "菲律宾语"),
        ("粤语", "粤语"),
        ("四川话", "四川话"),
        ("Custom Hint", "Custom Hint"),
    ],
)
def test_language_aliases_and_custom_hints(build_prompt, hint, name):
    assert build_prompt([], hint) == f"语音转写成{name}："


def test_auto_preserves_hotwords_and_itn(build_prompt):
    assert build_prompt(["达摩院", "FunASR"], "auto", itn=False) == (
        "请结合上下文信息，更加准确地完成语音转写任务。"
        "如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n"
        "热词列表：[达摩院, FunASR]\n语音转写，不进行文本规整："
    )


@pytest.mark.parametrize("phrase", ["滨海新区", "Open Source", "频道 20"])
def test_single_hotword_keeps_the_whole_phrase(build_prompt, phrase):
    prompt = build_prompt(phrase, "zh")
    assert prompt == build_prompt([phrase], "zh")
    assert f"热词列表：[{phrase}]\n语音转写成中文：" in prompt


@pytest.mark.parametrize("value", ["", "  ", None])
def test_blank_hotwords_do_not_add_context(build_prompt, value):
    assert build_prompt(value) == build_prompt([])
