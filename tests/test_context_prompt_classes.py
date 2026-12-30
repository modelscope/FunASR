"""Both registered context prompt classes must work with the Fun-ASR dataset."""

import pytest

import funasr.datasets.fun_asr_datasets.multicontext_prompt  # registers the classes
from funasr.register import tables


@pytest.mark.parametrize("name", ["MultiContextPrompt", "MultiContextPromptNew"])
@pytest.mark.parametrize(
    "user_prompt, header", [("语音转写：", "请结合"), ("Speech transcription:", "Please combine")]
)
def test_dataset_calls(name, user_prompt, header):
    prompt_class = tables.prompt_classes.get(name)()

    # FunASR.__getitem__ makes these two calls for every turn.
    language = prompt_class.detect_language(user_prompt)
    prompt = prompt_class.get_prompt({"hotwords": "FunASR, ModelScope"}, language)

    assert prompt.startswith(header)
    assert "FunASR" in prompt and "ModelScope" in prompt


def test_inference_prompt_without_negative_hotwords():
    prompt_class = tables.prompt_classes.get("MultiContextPrompt")()

    prompt = prompt_class.get_inference_prompt({"hotwords": "FunASR, ModelScope"}, "en")

    assert "FunASR" in prompt and "ModelScope" in prompt
