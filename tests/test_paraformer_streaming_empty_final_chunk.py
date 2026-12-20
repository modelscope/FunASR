"""Streaming Paraformer must flush on an empty final chunk at any client sample rate.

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

    def generate_chunk(self, speech, speech_lengths=None, **kwargs):
        return ["tail"] if kwargs["is_final"] else ["chunk"]


def _auto_model():
    auto_model = AutoModel.__new__(AutoModel)
    auto_model.model = _Streaming()
    auto_model.vad_model = auto_model.punc_model = auto_model.spk_model = None
    auto_model._reset_runtime_configs = lambda: None
    auto_model.kwargs = {
        "batch_size": 1,
        "disable_pbar": True,
        "device": "cpu",
        "frontend": WavFrontendOnline(cmvn_file=None, fs=16000, lfr_m=7, lfr_n=6),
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

    assert [first[0]["text"], last[0]["text"]] == ["chunk", "tail"]
