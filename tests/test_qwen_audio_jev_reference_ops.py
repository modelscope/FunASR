"""Checkpoint-free fingerprints from native torch 2.8 CUDA sum and mean on an L20Z."""

import hashlib
from math import prod

import numpy as np
import pytest
import torch

from funasr.models.qwen_audio_jev.vllm_reference_ops import legacy_lastdim_mean, legacy_lastdim_sum


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "width,rows,layout,dtype,reduce,expected",
    [
        (
            8,
            149,
            "rows",
            torch.float32,
            legacy_lastdim_sum,
            "732ed0e7bfcf58d962f5a696acfa6f714ee68cee00bf47040e5cd173a7f3e1ec",
        ),
        (
            128,
            15,
            "rows",
            torch.float32,
            legacy_lastdim_mean,
            "3304927c12742586ca12077ca9e4c794d0523a2f913559cfbb15d55e098ee292",
        ),
        (
            1536,
            3,
            "rows",
            torch.float32,
            legacy_lastdim_mean,
            "8e2fae90989f28ee157c168a617429aa9f9685c36caf3dce49463a6ba5b6fe41",
        ),
        (
            2048,
            174,
            "padded",
            torch.float32,
            legacy_lastdim_mean,
            "a963e0fefe43301d458ea24546871690614bd88db6c6c257788afb17de07c6ac",
        ),
        (
            128,
            149,
            "convolution",
            torch.bfloat16,
            legacy_lastdim_sum,
            "5d021ec8abe88788d7eb8a1995021796356ddb2bc5b71cf0c388dbb41554e73f",
        ),
        (
            128,
            17,
            "convolution",
            torch.float32,
            legacy_lastdim_mean,
            "efad5bdf5c31e48734fe4e8efbef57c534a499af67b96d16bb726fcef0355531",
        ),
        (
            8,
            17,
            "routed",
            torch.float32,
            legacy_lastdim_sum,
            "894c561a019ad373ba8c137a8b15cc055122adbbd25c20c3e13686d2f25bf191",
        ),
    ],
)
def test_released_cuda_reduction_order(width, rows, layout, dtype, reduce, expected, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.Generator(np.random.PCG64(472 + rows + width))
    shape = {
        "rows": (rows, width),
        "padded": (rows, width + 8),
        "convolution": (2, width, rows),
        "routed": (rows, width, 2048),
    }[layout]
    x = torch.from_numpy(rng.standard_normal(prod(shape), dtype=np.float32))
    x = x.to(device, dtype).view(shape)
    if layout == "padded":
        x = x[:, :width]
    elif layout == "convolution":
        x = x.permute(2, 0, 1)
    elif layout == "routed":
        x = x.transpose(-1, -2)
    result = reduce(x, keepdim=True)
    assert result.shape == (*x.shape[:-1], 1)
    assert result.dtype == dtype
    bits = result.cpu().contiguous().view(torch.uint8).numpy().tobytes()
    assert hashlib.sha256(bits).hexdigest() == expected
