import sys
from unittest.mock import MagicMock

import torch

from funasr.models.glm_asr.model import GLMASR


def test_loads_the_transformers_model_that_generates_text(monkeypatch, tmp_path):
    transformers = MagicMock()
    # Transformers 5.10 and later return the model without its language model head here.
    transformers.AutoModel.from_pretrained.return_value = torch.nn.Module()
    transformers.AutoProcessor.from_pretrained.return_value.batch_decode.return_value = ["text"]
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    results, _ = GLMASR(model_path=str(tmp_path), device="cpu").inference("recording.wav")

    assert results == [{"key": "sample_0", "text": "text"}]
