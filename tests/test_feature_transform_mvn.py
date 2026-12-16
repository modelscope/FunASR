"""Regression tests for GlobalMVN and utterance_mvn padding handling in feature_transform."""

import numpy as np
import pytest
import torch

from funasr.frontends.utils.feature_transform import GlobalMVN, UtteranceMVN, utterance_mvn


def test_global_mvn_zeros_padded_frames(tmp_path):
    stats = np.array([6.0, 10.0, 26.0, 58.0, 2.0], dtype=np.float64)
    stats_path = tmp_path / "stats.npy"
    np.save(stats_path, stats)

    layer = GlobalMVN(str(stats_path), norm_means=True, norm_vars=True)
    x = torch.tensor(
        [
            [[1.0, 3.0], [5.0, 7.0], [0.0, 0.0], [0.0, 0.0]],
            [[2.0, 4.0], [4.0, 6.0], [6.0, 8.0], [8.0, 10.0]],
        ],
        dtype=torch.float32,
    )
    ilens = torch.tensor([2, 4])

    out, out_lens = layer(x.clone(), ilens)

    assert out_lens is ilens
    torch.testing.assert_close(out[0, :2], torch.tensor([[-1.0, -1.0], [1.0, 1.0]]))
    assert torch.count_nonzero(out[0, 2:]) == 0


def test_global_mvn_supports_autograd_and_var_only_padding(tmp_path):
    stats = np.array([6.0, 26.0, 2.0], dtype=np.float64)
    stats_path = tmp_path / "stats.npy"
    np.save(stats_path, stats)

    layer = GlobalMVN(str(stats_path), norm_means=False, norm_vars=True)
    x = torch.tensor([[[2.0], [6.0], [99.0]]], dtype=torch.float32, requires_grad=True)
    ilens = torch.tensor([2])

    out, _ = layer(x, ilens)
    torch.testing.assert_close(out, torch.tensor([[[1.0], [3.0], [0.0]]]))
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[0, 2, 0].item() == 0.0


@pytest.mark.parametrize("pad_value", [0.0, 99.0])
@pytest.mark.parametrize(
    ("norm_means", "norm_vars", "expected"),
    [
        (True, True, [-1.0, 1.0, 0.0, 0.0]),
        (True, False, [-2.0, 2.0, 0.0, 0.0]),
        (False, True, [0.5, 2.5, 0.0, 0.0]),
        (False, False, [1.0, 5.0, 0.0, 0.0]),
    ],
)
def test_utterance_mvn_excludes_padding_from_stats_and_output(
    pad_value, norm_means, norm_vars, expected
):
    x = torch.tensor([[[1.0], [5.0], [pad_value], [pad_value]]], dtype=torch.float32)
    ilens = torch.tensor([2])

    out, out_lens = utterance_mvn(x.clone(), ilens, norm_means=norm_means, norm_vars=norm_vars)

    assert out_lens is ilens
    torch.testing.assert_close(out.flatten(), torch.tensor(expected), rtol=1e-6, atol=1e-6)


def test_utterance_mvn_matches_unpadded_single_utterance_and_supports_autograd():
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(2, 10, 4, generator=gen, dtype=torch.float64) * 2.0 + 3.0
    ilens = torch.tensor([6, 10])
    layer = UtteranceMVN(norm_means=True, norm_vars=True)

    batched, _ = layer(x.clone(), ilens)
    single, _ = layer(x[:1, :6].clone(), torch.tensor([6]))
    torch.testing.assert_close(batched[0, :6], single[0], rtol=1e-12, atol=1e-12)
    assert torch.count_nonzero(batched[0, 6:]) == 0

    x_grad = x.clone().requires_grad_(True)
    out, _ = layer(x_grad, ilens)
    out.pow(2).sum().backward()
    assert torch.isfinite(x_grad.grad).all()
    assert torch.count_nonzero(x_grad.grad[0, 6:]) == 0
