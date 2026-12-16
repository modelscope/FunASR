import math

import numpy as np
import pytest
import torch

from funasr.frontends.utils.log_mel import LogMel


@pytest.mark.parametrize("log_base", [math.e, 3, 4.0, 0.5, np.float32(4.0), torch.tensor(4.0)])
def test_log_mel_custom_log_base_matches_change_of_base(log_base):
    feat = torch.linspace(0.1, 2.0, steps=2 * 5 * 257).reshape(2, 5, 257)
    ilens = torch.tensor([5, 3], dtype=torch.long)

    natural = LogMel(fs=16000, n_fft=512, n_mels=80, log_base=None)
    custom = LogMel(fs=16000, n_fft=512, n_mels=80, log_base=log_base)

    expected_nat, expected_lens = natural(feat, ilens)
    actual, actual_lens = custom(feat, ilens)

    base_value = float(log_base.item()) if isinstance(log_base, torch.Tensor) else float(log_base)
    expected = expected_nat / math.log(base_value)
    assert torch.equal(actual_lens, expected_lens)
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.equal(actual[1, 3:], torch.zeros_like(actual[1, 3:]))


def test_log_mel_standard_bases_and_default_ilens():
    feat = torch.rand(2, 4, 257)

    nat, nat_lens = LogMel(log_base=None)(feat)
    log2, log2_lens = LogMel(log_base=2.0)(feat)
    log10, log10_lens = LogMel(log_base=10.0)(feat)

    expected_lens = torch.tensor([4, 4], dtype=torch.long)
    assert torch.equal(nat_lens, expected_lens)
    assert torch.equal(log2_lens, expected_lens)
    assert torch.equal(log10_lens, expected_lens)
    assert torch.allclose(log2, nat / math.log(2.0), atol=1e-5)
    assert torch.allclose(log10, nat / math.log(10.0), atol=1e-5)


def test_log_mel_custom_log_base_preserves_dtype_and_autograd():
    feat = torch.rand(1, 3, 257, dtype=torch.float64, requires_grad=True)
    module = LogMel(log_base=4.0).double()

    out, _ = module(feat)
    assert out.dtype == torch.float64
    out.sum().backward()
    assert feat.grad is not None
    assert torch.isfinite(feat.grad).all()


@pytest.mark.parametrize(
    "invalid_base",
    [
        0,
        0.0,
        -2.0,
        1,
        1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        np.bool_(True),
        torch.tensor(True),
        torch.tensor(4.0 + 0.0j),
        torch.tensor(4.0 + 2.0j),
        torch.tensor([2.0, 4.0]),
    ],
)
def test_log_mel_rejects_invalid_log_base(invalid_base):
    with pytest.raises(ValueError, match="log_base"):
        LogMel(log_base=invalid_base)
