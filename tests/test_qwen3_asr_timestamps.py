import sys
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from funasr.models.qwen3_asr import model as qwen3_model


def test_qwen3_asr_returns_timestamps_in_milliseconds(monkeypatch, tmp_path):
    # qwen-asr's ForcedAlignItem reports start_time and end_time in seconds.
    items = [
        types.SimpleNamespace(start_time=0.4, end_time=0.64),
        types.SimpleNamespace(start_time=1.001, end_time=2.01),
    ]

    class FakeQwen3ASRModel:
        forced_aligner = object()

        @classmethod
        def from_pretrained(cls, model_path, **kwargs):
            return cls()

        def transcribe(self, audio, **kwargs):
            result = types.SimpleNamespace(
                text="ni hao",
                language="Chinese",
                time_stamps=types.SimpleNamespace(items=items),
            )
            return [result]

    monkeypatch.setattr(qwen3_model, "_check_qwen3_asr_dependencies", lambda: None)
    monkeypatch.setitem(
        sys.modules, "qwen_asr", types.SimpleNamespace(Qwen3ASRModel=FakeQwen3ASRModel)
    )
    model = qwen3_model.Qwen3ASR(model=str(tmp_path), device="cpu")

    results, _ = model.inference(
        [np.zeros(48000, dtype=np.float32)], key=["utt"], return_time_stamps=True
    )

    assert results[0]["timestamp"] == [[400, 640], [1001, 2010]]
