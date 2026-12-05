"""Regression tests for MultiChannelFrontend initialization and multi-channel batching."""

import pytest
import torch

from funasr.frontends.default import MultiChannelFrontend


def test_init_accepts_win_length_and_hop_length():
    fe = MultiChannelFrontend(
        fs=16000, n_fft=512, win_length=400, hop_length=160, n_mels=8, mc=False
    )
    assert fe.win_length == 400
    assert fe.hop_length == 160
    assert fe.stft.win_length == 400
    assert fe.stft.hop_length == 160


def test_init_converts_frame_ms_using_sample_rate():
    fe = MultiChannelFrontend(
        fs=8000, n_fft=256, frame_length=25, frame_shift=10, n_mels=8, mc=False
    )
    assert fe.win_length == 200
    assert fe.hop_length == 80


@pytest.mark.parametrize(
    "window_kwargs",
    [
        {},
        {"win_length": 400},
        {"hop_length": 160},
        {"frame_length": 25},
        {"frame_shift": 10},
        {"win_length": 400, "hop_length": 160, "frame_length": 25, "frame_shift": 10},
        {"win_length": 400, "frame_shift": 10},
    ],
)
def test_init_rejects_missing_or_mixed_window_arguments(window_kwargs):
    with pytest.raises(ValueError):
        MultiChannelFrontend(fs=16000, n_fft=512, n_mels=8, mc=False, **window_kwargs)


def test_mc_forward_uses_configured_n_mels_and_aligns_batch_lengths():
    fe = MultiChannelFrontend(
        fs=16000, n_fft=512, frame_length=25, frame_shift=10, n_mels=40, center=False, mc=True
    ).eval()
    samples = torch.randn(2, 2400, 3)
    lengths = torch.tensor([1200, 2400])
    with torch.no_grad():
        feats, feats_lens, channel_size = fe(samples, lengths)

    assert channel_size == 3
    assert feats.shape == (6, 12, 40)
    assert feats_lens.tolist() == [5, 5, 5, 12, 12, 12]


def test_mc_forward_lengths_order_with_80_mels_and_single_channel_batch():
    fe = MultiChannelFrontend(
        fs=16000, n_fft=512, frame_length=25, frame_shift=10, n_mels=80, center=False, mc=True
    ).eval()
    with torch.no_grad():
        feats_2x2, lens_2x2, ch_2x2 = fe(torch.randn(2, 2400, 2), torch.tensor([1200, 2400]))
        feats_1x1, lens_1x1, ch_1x1 = fe(torch.randn(1, 1200, 1), torch.tensor([1200]))
        feats_none, lens_none, ch_none = fe(torch.randn(2, 1200, 2), None)

    assert ch_2x2 == 2
    assert feats_2x2.shape == (4, 12, 80)
    assert lens_2x2.tolist() == [5, 5, 12, 12]
    assert ch_1x1 == 1
    assert feats_1x1.shape == (1, 5, 80)
    assert lens_1x1.ndim == 1
    assert lens_1x1.tolist() == [5]
    assert ch_none == 2
    assert feats_none.shape == (4, 5, 80)
    assert lens_none is None
