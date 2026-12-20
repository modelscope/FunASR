"""Small encoder activations must not acquire a zero FP16 scale."""

import pytest
import torch

from funasr.utils.export_utils import _rescale_encoder_model


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders0 = torch.nn.Identity()
        self.encoders = torch.nn.ModuleList([torch.nn.Identity()])

    def forward(self, x):
        x = self.encoders0(x)
        for layer in self.encoders:
            x = layer(x)
        return x


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Module()
        self.encoder.model = _Encoder()

    def forward(self, x):
        return self.encoder.model(x)


@pytest.mark.parametrize('amplitude', [0.0, 1.0, 128.0, 32767.0])
def test_small_encoder_activations_do_not_need_rescaling(monkeypatch, amplitude):
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self: self)
    monkeypatch.setattr(torch.nn.Module, 'cuda', lambda self: self)
    model = _Model()
    inputs = (torch.full((2, 3, 4), amplitude),)
    expected = model(*inputs).clone()

    _rescale_encoder_model(model, inputs)

    actual = model(*inputs)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
