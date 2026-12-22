import pytest
import torch
from torch_complex.tensor import ComplexTensor

from funasr.frontends.utils.stft import Stft


@pytest.mark.parametrize("window", ["hann", "hamming", "povey", "POVEY", None])
def test_stft_inverse_roundtrip_across_windows(window):
    torch.manual_seed(0)
    wavs = torch.randn(2, 1600)
    ilens = torch.tensor([1600, 1600], dtype=torch.long)

    stft = Stft(n_fft=512, win_length=400, hop_length=160, window=window)
    spec, _ = stft(wavs, ilens)
    rec, rec_lens = stft.inverse(spec, ilens)

    assert torch.equal(rec_lens, ilens)
    assert rec.shape == wavs.shape
    assert torch.allclose(rec, wavs, atol=1e-5)


@pytest.mark.parametrize("input_kind", ["real_imag", "torch_complex", "complex_tensor"])
@pytest.mark.parametrize("window", ["hann", "povey"])
def test_stft_inverse_accepts_all_complex_representations(input_kind, window):
    torch.manual_seed(1)
    wavs = torch.randn(2, 1600)
    ilens = torch.tensor([1600, 1600], dtype=torch.long)

    stft = Stft(n_fft=512, win_length=400, hop_length=160, window=window)
    spec, _ = stft(wavs, ilens)

    if input_kind == "real_imag":
        inv_input = spec
    elif input_kind == "torch_complex":
        inv_input = torch.complex(spec[..., 0], spec[..., 1])
    else:
        inv_input = ComplexTensor(spec[..., 0], spec[..., 1])

    rec, rec_lens = stft.inverse(inv_input, ilens)
    assert torch.equal(rec_lens, ilens)
    assert torch.allclose(rec, wavs, atol=1e-5)


@pytest.mark.parametrize("onesided", [True, False])
@pytest.mark.parametrize("normalized", [False, True])
def test_stft_inverse_onesided_normalized_and_default_ilens(onesided, normalized):
    torch.manual_seed(2)
    wavs = torch.randn(2, 1600)

    stft = Stft(
        n_fft=512,
        win_length=400,
        hop_length=160,
        window="povey",
        onesided=onesided,
        normalized=normalized,
    )
    spec, _ = stft(wavs)
    rec, rec_lens = stft.inverse(spec)

    assert rec_lens is None
    assert rec.shape == wavs.shape
    assert torch.allclose(rec, wavs, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stft_inverse_preserves_dtype_and_autograd(dtype):
    torch.manual_seed(3)
    wavs = torch.randn(2, 1600, dtype=dtype)
    ilens = torch.tensor([1600, 1600], dtype=torch.long)

    stft = Stft(n_fft=512, win_length=400, hop_length=160, window="povey")
    spec, _ = stft(wavs, ilens)
    spec = spec.detach().clone().requires_grad_(True)

    rec, _ = stft.inverse(spec, ilens)
    assert rec.dtype == dtype
    atol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.allclose(rec, wavs, atol=atol)

    rec.pow(2).sum().backward()
    assert spec.grad is not None
    assert torch.isfinite(spec.grad).all()


@pytest.mark.parametrize("window", ["hann", "povey"])
@pytest.mark.parametrize(
    "bad_input",
    [
        torch.tensor(1.0),
        torch.randn(2, 11, 257),
        torch.randn(2, 11, 2),
        torch.randn(2, 11, 257, 3),
        torch.zeros(2, 11, 257, 2, dtype=torch.int64),
        torch.zeros(2, 11, 257, 2, dtype=torch.bool),
        torch.randn(11, 257, dtype=torch.complex64),
        torch.randn(2, 11, 1, 257, dtype=torch.complex64),
        ComplexTensor(torch.randn(11, 257), torch.randn(11, 257)),
    ],
)
def test_stft_inverse_rejects_invalid_input(window, bad_input):
    stft = Stft(n_fft=512, win_length=400, hop_length=160, window=window)
    with pytest.raises(TypeError, match="Invalid input type"):
        stft.inverse(bad_input)


@pytest.mark.parametrize("window", ["hann", "povey", None])
@pytest.mark.parametrize("n_fft,win_length", [(512, 400), (512, 512), (511, 400)])
@pytest.mark.parametrize("onesided", [True, False])
@pytest.mark.parametrize("normalized", [False, True])
def test_stft_librosa_fallback_matches_torch_stft(
    monkeypatch, window, n_fft, win_length, onesided, normalized
):
    torch.manual_seed(4)
    wavs = torch.randn(2, 1600)
    ilens = torch.tensor([1600, 1200], dtype=torch.long)

    stft = Stft(
        n_fft=n_fft,
        win_length=win_length,
        hop_length=160,
        window=window,
        center=True,
        onesided=onesided,
        normalized=normalized,
    )
    stft.eval()

    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: True)
    expected, expected_lens = stft(wavs, ilens)

    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: False)
    actual, actual_lens = stft(wavs, ilens)

    assert torch.equal(actual_lens, expected_lens)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("center", [True, False])
def test_stft_librosa_fallback_multichannel_dtype_and_grad_input(monkeypatch, dtype, center):
    torch.manual_seed(5)
    wavs = torch.randn(2, 1600, 3, dtype=dtype, requires_grad=True)
    ilens = torch.tensor([1600, 1200], dtype=torch.long)

    stft = Stft(
        n_fft=512,
        win_length=400,
        hop_length=160,
        window="povey",
        center=center,
        normalized=True,
    )
    stft.eval()

    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: True)
    expected, expected_lens = stft(wavs, ilens)

    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: False)
    actual, actual_lens = stft(wavs, ilens)

    atol = 1e-11 if dtype == torch.float64 else 1e-4
    assert torch.equal(actual_lens, expected_lens)
    assert actual.dtype == dtype
    assert torch.allclose(actual, expected, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stft_cpu_training_without_mkl_preserves_gradients(monkeypatch, dtype):
    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: False)
    wavs = torch.randn(2, 256, dtype=dtype, requires_grad=True)
    stft = Stft(n_fft=64, win_length=40, hop_length=16, window="hann").train()

    spec, _ = stft(wavs)
    expected = torch.stft(
        wavs, n_fft=64, hop_length=16, win_length=40,
        window=torch.hann_window(40, dtype=dtype), return_complex=True,
    )
    torch.testing.assert_close(spec, torch.view_as_real(expected).transpose(1, 2))
    spec.square().mean().backward()
    assert torch.isfinite(wavs.grad).all()
    assert torch.count_nonzero(wavs.grad) > 0


def test_stft_cpu_training_without_mkl_propagates_backend_errors(monkeypatch):
    def unavailable(*args, **kwargs):
        raise NotImplementedError("FFT backend unavailable")

    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: False)
    monkeypatch.setattr(torch, "stft", unavailable)
    stft = Stft(n_fft=64, win_length=40, hop_length=16).train()

    with pytest.raises(NotImplementedError, match="FFT backend unavailable"):
        stft(torch.randn(1, 256))


def test_stft_librosa_fallback_rectangular_window_ignores_default_device(monkeypatch):
    if not hasattr(torch.device("cpu"), "__enter__"):
        pytest.skip("torch.device context manager is not available in this PyTorch version")

    torch.manual_seed(0)
    wavs = torch.randn(2, 256)
    stft = Stft(n_fft=64, win_length=40, hop_length=13, window=None).eval()
    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: False)

    expected, expected_lens = stft(wavs)
    with torch.device("meta"):
        actual, actual_lens = stft(wavs)

    assert expected_lens is None
    assert actual_lens is None
    assert actual.device == expected.device
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)
