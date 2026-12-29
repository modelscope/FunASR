"""Transcript and hotword files are UTF-8, whatever the platform's locale encoding is."""

import builtins
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from funasr.auto.auto_model import prepare_data_iterator
from funasr.datasets.fun_asr_datasets.multicontext_prompt import MultiContextPrompt
from funasr.utils.load_utils import load_audio_text_image_video

TEXT = "欢迎大家来体验达摩院推出的语音识别模型"


@pytest.fixture
def gbk_locale(monkeypatch):
    real_open = builtins.open

    def gbk_default_open(file, mode="r", *args, **kwargs):
        # Simulate a Chinese Windows locale: text mode without an explicit encoding.
        if "b" not in mode and kwargs.get("encoding") is None and len(args) < 2:
            kwargs["encoding"] = "cp936"
            kwargs.setdefault("errors", "replace")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", gbk_default_open)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_batched_transcript_files_are_read_as_utf8(encoding, tmp_path, gbk_locale):
    # Forced alignment on lists of files: input=([wav, ...], [txt, ...]).
    wav = tmp_path / "utt1.wav"
    soundfile.write(str(wav), np.zeros(1600, dtype="float32"), 16000)
    text = tmp_path / "utt1.txt"
    text.write_text(TEXT, encoding=encoding)
    data_type = ("sound", "text")

    _, data = prepare_data_iterator(([str(wav)], [str(text)]), data_type=data_type)
    _, texts = load_audio_text_image_video(
        data, data_type=data_type, tokenizer=SimpleNamespace(encode=list)
    )

    assert texts == [list(TEXT)]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_context_hotword_file_is_read_as_utf8(encoding, tmp_path, gbk_locale):
    hotwords = tmp_path / "hotwords.txt"
    hotwords.write_text("达摩院\n语音识别\n", encoding=encoding)

    assert MultiContextPrompt.get_hotwords_list(None, str(hotwords)) == (["达摩院", "语音识别"], 2)
