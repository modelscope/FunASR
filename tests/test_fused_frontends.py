import pytest
import torch

from funasr.frontends.fused import FusedFrontends


@pytest.mark.parametrize(
    "hop_lengths,expected_gcd,expected_factors",
    [
        ((160, 320), 160, [1, 2]),
        ((160, 240), 80, [2, 3]),
    ],
)
def test_fused_frontends_preserves_per_utterance_lengths_and_masks_padding(
    hop_lengths, expected_gcd, expected_factors
):
    torch.manual_seed(0)
    wavs = torch.randn(2, 16000)
    wavs[1, 8000:] = 0.0
    ilens = torch.tensor([16000, 8000], dtype=torch.long)

    fused = FusedFrontends(
        frontends=[
            {
                "frontend_type": "default",
                "n_mels": 80,
                "n_fft": 512,
                "win_length": 400,
                "hop_length": hop_lengths[0],
            },
            {
                "frontend_type": "default",
                "n_mels": 40,
                "n_fft": 512,
                "win_length": 400,
                "hop_length": hop_lengths[1],
            },
        ],
        proj_dim=32,
        fs=16000,
    )
    for layer in fused.projection_layers:
        torch.nn.init.constant_(layer.bias, 1.5)

    assert type(fused.gcd) is int
    assert fused.gcd == expected_gcd
    assert all(type(factor) is int for factor in fused.factors)
    assert fused.factors == expected_factors

    feats, feats_lens = fused(wavs, ilens)

    expected_lens = (
        torch.stack(
            [fl * factor for (_, fl), factor in zip(fused.feats, fused.factors)],
            dim=0,
        )
        .min(dim=0)
        .values.clamp(max=feats.shape[1])
    )
    assert feats.shape == (2, feats.shape[1], 64)
    assert torch.equal(feats_lens, expected_lens)
    assert feats_lens[1] < feats_lens[0]
    assert torch.equal(
        feats[1, feats_lens[1] :],
        torch.zeros_like(feats[1, feats_lens[1] :]),
    )
    assert feats[1, : feats_lens[1]].abs().sum() > 0


def test_fused_frontends_keeps_projection_layers_on_cpu_during_init(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fused = FusedFrontends(
        frontends=[
            {
                "frontend_type": "default",
                "n_mels": 80,
                "n_fft": 512,
                "win_length": 400,
                "hop_length": 160,
            }
        ],
        proj_dim=16,
        fs=16000,
    )
    for param in fused.parameters():
        assert param.device.type == "cpu"

    wavs = torch.randn(2, 3200)
    ilens = torch.tensor([3200, 1600], dtype=torch.long)
    feats, feats_lens = fused(wavs, ilens)
    assert feats.device.type == "cpu"
    assert feats_lens[1] < feats_lens[0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fused_frontends_default_ilens_and_autograd(dtype):
    torch.manual_seed(1)
    wavs = torch.randn(2, 4800, dtype=dtype)
    ilens = torch.tensor([4800, 2400], dtype=torch.long)

    fused = FusedFrontends(
        frontends=[
            {
                "frontend_type": "default",
                "n_mels": 40,
                "n_fft": 512,
                "win_length": 400,
                "hop_length": 160,
            },
            {
                "frontend_type": "default",
                "n_mels": 20,
                "n_fft": 512,
                "win_length": 400,
                "hop_length": 320,
            },
        ],
        proj_dim=16,
        fs=16000,
    )

    feats, feats_lens = fused(wavs, ilens)
    assert feats.dtype == torch.float32
    assert feats_lens.dtype == torch.long
    assert feats_lens.device == feats.device
    assert torch.equal(
        feats[1, feats_lens[1] :],
        torch.zeros_like(feats[1, feats_lens[1] :]),
    )
    feats.pow(2).sum().backward()
    for param in fused.projection_layers.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()

    feats_no_len, lens_no_len = fused(wavs, None)
    assert feats_no_len.dtype == torch.float32
    assert lens_no_len.dtype == torch.long
    assert lens_no_len.device == feats_no_len.device
    assert torch.equal(
        lens_no_len,
        torch.full((2,), feats_no_len.shape[1], dtype=torch.long),
    )

    feats_omitted_len, lens_omitted_len = fused(wavs)
    assert torch.allclose(feats_omitted_len, feats_no_len)
    assert torch.equal(lens_omitted_len, lens_no_len)


def test_fused_frontends_handles_mixed_none_and_tensor_lengths():
    class _StubFrontend(torch.nn.Module):
        def __init__(self, out_dim, hop_length, return_lengths):
            super().__init__()
            self._out_dim = out_dim
            self.hop_length = hop_length
            self._return_lengths = return_lengths

        def output_size(self):
            return self._out_dim

        def forward(self, input, input_lengths=None):
            bs = input.shape[0]
            frames = input.shape[1] // self.hop_length
            feats = torch.ones((bs, frames, self._out_dim), dtype=input.dtype, device=input.device)
            if not self._return_lengths or input_lengths is None:
                return feats, None
            lens = (input_lengths // self.hop_length).to(dtype=torch.int32)
            return feats, lens

    fused = FusedFrontends(
        frontends=[
            {"frontend_type": "default", "n_mels": 8, "hop_length": 160},
            {"frontend_type": "default", "n_mels": 4, "hop_length": 320},
        ],
        proj_dim=6,
        fs=16000,
    )
    fused.frontends = torch.nn.ModuleList(
        [
            _StubFrontend(out_dim=8, hop_length=160, return_lengths=True),
            _StubFrontend(out_dim=4, hop_length=320, return_lengths=False),
        ]
    )
    for layer in fused.projection_layers:
        torch.nn.init.constant_(layer.bias, 1.0)

    wavs = torch.randn(2, 1600, dtype=torch.float64)
    ilens = torch.tensor([1600, 800], dtype=torch.long)
    fused.projection_layers.to(dtype=torch.float64)

    feats, feats_lens = fused(wavs, ilens)
    assert feats.dtype == torch.float64
    assert feats.shape == (2, 10, 12)
    assert feats_lens.dtype == torch.long
    assert torch.equal(feats_lens, torch.tensor([10, 5], dtype=torch.long))
    assert torch.equal(feats[1, 5:], torch.zeros_like(feats[1, 5:]))
    assert feats[1, :5].abs().sum() > 0


@pytest.mark.parametrize("empty_frontends", [None, []])
def test_fused_frontends_rejects_empty_frontends(empty_frontends):
    with pytest.raises(ValueError, match="frontends"):
        FusedFrontends(frontends=empty_frontends)
