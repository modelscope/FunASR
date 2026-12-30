"""Streaming Paraformer must preserve short final chunks and flush on empty input.

funasr_wss_server.py ends a segment with ``generate(input=b"", is_final=True, fs=audio_fs)``
when it has just sent the buffered audio, for example after 10 packets at chunk_interval 10.
"""

import pytest
import torch

from funasr.auto.auto_model import AutoModel
from funasr.frontends.wav_frontend import WavFrontendOnline
from funasr.models.paraformer_streaming.model import ParaformerStreaming


class _Streaming(ParaformerStreaming):
    """Real inference() around a fake decoder, so no weights are needed."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.beam_search = None
        self.ctc = None
        self.features = []

    def generate_chunk(self, speech, speech_lengths=None, **kwargs):
        if kwargs["cache"]["encoder"]["tail_chunk"]:
            assert kwargs["is_final"]
            return ["tail"]
        self.features.append(speech)
        return ["final"] if kwargs["is_final"] else ["chunk"]


def _auto_model():
    auto_model = AutoModel.__new__(AutoModel)
    auto_model.model = _Streaming()
    auto_model.vad_model = auto_model.punc_model = auto_model.spk_model = None
    auto_model._reset_runtime_configs = lambda: None
    auto_model.kwargs = {
        "batch_size": 1,
        "disable_pbar": True,
        "device": "cpu",
        "frontend": WavFrontendOnline(cmvn_file=None, fs=16000, lfr_m=7, lfr_n=6, dither=0.0),
        "frontend_conf": {"n_mels": 80, "lfr_m": 7},
        "encoder_conf": {"output_size": 8},
    }
    return auto_model


@pytest.mark.parametrize("fs", [8000, 16000, 44100])
def test_empty_final_chunk_flushes_the_stream(fs):
    model = _auto_model()
    options = {"cache": {}, "chunk_size": [5, 10, 5], "fs": fs}
    pcm_600ms = b"\x01\x00" * (fs * 600 // 1000)

    first = model.generate(input=pcm_600ms, is_final=False, **options)
    last = model.generate(input=b"", is_final=True, **options)

    assert [first[0]["text"], last[0]["text"]] == ["chunk", " tail"]


@pytest.mark.parametrize(
    "samples,split", [(400, 0), (959, 959), (10000, 9600), (10559, 10000), (10559, 10559)]
)
def test_short_final_chunk_matches_one_shot_features(samples, split):
    model = _auto_model()
    audio = torch.randn(samples, generator=torch.Generator().manual_seed(0))
    frontend = model.kwargs["frontend"]
    expected, _ = frontend(audio[None], torch.tensor([samples]), cache={}, is_final=True)

    cache = {}
    if split:
        model.generate(input=audio[:split], cache=cache, is_final=False)
    last = model.generate(input=audio[split:], cache=cache, is_final=True)

    # Only a packet of 600 ms has given a "chunk" before.
    assert last[0]["text"] == (" final" if split >= 9600 else "final")
    torch.testing.assert_close(torch.cat(model.model.features, dim=1), expected)


@pytest.mark.parametrize("samples", [0, 1, 399])
def test_no_new_frame_flushes_only_an_active_stream(samples):
    model = _auto_model()
    cache = {}
    model.generate(input=torch.zeros(9600), cache=cache, is_final=False)
    last = model.generate(input=torch.zeros(samples), cache=cache, is_final=True)
    assert last[0]["text"] == " tail"

    # The reset cache contains only initial padding, with no overlap to decode.
    empty = model.generate(input=torch.zeros(samples), cache=cache, is_final=True, key="new")
    assert empty == [{"key": "new", "text": ""}]


@pytest.mark.parametrize("samples", [400, 800, 959, 960, 1280])
def test_short_digital_silence_does_not_start_a_decoder(samples):
    model = _auto_model()
    cache = {}
    result = model.generate(input=torch.zeros(samples), cache=cache, is_final=True, key="quiet")

    assert result == [{"key": "quiet", "text": ""}]
    assert not model.model.features
    assert not cache["encoder_started"]


@pytest.mark.parametrize("prefix", [200, 9600])
def test_zero_tail_keeps_buffered_audio_and_active_speech(prefix):
    model = _auto_model()
    cache = {}
    model.generate(input=torch.ones(prefix), cache=cache, is_final=False)
    result = model.generate(input=torch.zeros(400), cache=cache, is_final=True)

    assert result[0]["text"] == ("final" if prefix == 200 else " final")
    assert len(model.model.features) == (1 if prefix == 200 else 2)


def test_quiet_nonzero_input_still_reaches_the_frontend():
    model = _auto_model()
    audio = torch.zeros(800)
    audio[100] = 1 / 32768
    result = model.generate(input=audio, cache={}, is_final=True)

    assert result[0]["text"] == "final"
    assert len(model.model.features) == 1


def test_joined_chunks_keep_the_spaces_between_english_words():
    model = _auto_model()
    chunks = [["he", "tri@@"], ["ed", "to"], [], ["think"], ["how"], ["开", "放"], ["it"]]
    outputs = iter([*chunks, ["next"]])
    model.model.generate_chunk = lambda *args, **kwargs: next(outputs)
    cache = {}

    def text(is_final):
        audio = torch.ones(4800 if is_final else 9600)
        return model.generate(input=audio, cache=cache, is_final=is_final)[0]["text"]

    texts = [text(is_final=chunk is chunks[-1]) for chunk in chunks]
    assert texts == ["he tri", "ed to", "", " think", " how", "开放", "it"]
    # The final chunk ended the stream, so the next text starts without a space.
    assert text(is_final=True) == "next"
