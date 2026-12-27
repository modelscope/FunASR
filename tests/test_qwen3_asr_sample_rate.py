import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from funasr.models.qwen3_asr import model as qwen3_model


@pytest.mark.parametrize("options, expected", [({}, 16000), ({"fs": 8000}, 8000)])
@pytest.mark.parametrize(
    "data_in, count",
    [
        (np.zeros(800, dtype=np.float32), 1),
        (np.zeros((2, 800), dtype=np.float32), 2),
        (torch.zeros(800), 1),
        (torch.zeros(2, 800), 2),
        ([np.zeros(800, dtype=np.float32), torch.zeros(800)], 2),
    ],
    ids=["array", "2d-array", "tensor", "2d-tensor", "list"],
)
def test_arrays_reach_qwen_asr_with_their_sample_rate(
    monkeypatch, tmp_path, data_in, count, options, expected
):
    received = []

    class FakeQwen3ASRModel:
        @classmethod
        def from_pretrained(cls, model_path, **kwargs):
            return cls()

        def transcribe(self, audio, **kwargs):
            received.extend(audio)
            return [
                types.SimpleNamespace(text="", language="", time_stamps=None) for _ in audio
            ]

    monkeypatch.setattr(qwen3_model, "_check_qwen3_asr_dependencies", lambda: None)
    monkeypatch.setitem(
        sys.modules, "qwen_asr", types.SimpleNamespace(Qwen3ASRModel=FakeQwen3ASRModel)
    )
    model = qwen3_model.Qwen3ASR(model=str(tmp_path), device="cpu")

    model.inference(data_in, key=["a", "b"][:count], **options)

    assert [(audio.shape, rate) for audio, rate in received] == [((800,), expected)] * count
