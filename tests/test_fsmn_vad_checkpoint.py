"""FSMN checkpoint compatibility without downloads or audio decoding."""

from unittest.mock import patch

import pytest
import torch

from funasr.auto.auto_model import AutoModel
from funasr.register import tables


@pytest.mark.parametrize(
    "sample_rate, prefix, options",
    [
        (8000, "", {}),
        (8000, "encoder.", {}),
        (8000, "module.encoder.", {}),
        (8000, "custom.", {"scope_map": "custom.,encoder."}),
        (16000, "encoder.", {}),
    ],
)
def test_fsmn_checkpoint_loads_encoder_weights(tmp_path, sample_rate, prefix, options):
    checkpoint = tmp_path / "model.pt"
    weights = {"weight": torch.tensor([[1.25, -2.0]]), "bias": torch.tensor([0.75])}
    torch.save({prefix + name: value for name, value in weights.items()}, checkpoint)

    with patch.dict(tables.encoder_classes, {"TestEncoder": torch.nn.Linear}):
        model, _ = AutoModel.build_model(
            model="FsmnVADStreaming",
            model_conf={"sample_rate": sample_rate},
            encoder="TestEncoder",
            encoder_conf={"in_features": 2, "out_features": 1},
            init_param=str(checkpoint),
            device="cpu",
            **options,
        )

    for name, value in weights.items():
        assert torch.equal(model.encoder.state_dict()[name], value)
