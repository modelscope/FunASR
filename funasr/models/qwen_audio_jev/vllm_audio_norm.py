"""Qwen3 Q/K normalization for the Jev-Tiny split audio encoder."""

from types import MethodType


def _audio_qk_norm(module, x):
    import torch

    from .vllm_reference_ops import legacy_lastdim_mean

    value = x.float()
    variance = legacy_lastdim_mean(value.square(), keepdim=True)
    normalized = value * torch.rsqrt(variance + module.variance_epsilon)
    # The official Qwen3 audio norm rounds before applying its BF16 weight.
    return module.weight * normalized.to(x.dtype)


def install_jev_audio_norm(encoder):
    """Use the reference FP32 reduction for each 128-channel audio attention head."""
    for layer in encoder.layers:
        for norm in (layer.self_attn.q_norm, layer.self_attn.k_norm):
            if tuple(norm.weight.shape) != (128,):
                raise ValueError("Expected the released Jev-Tiny audio Q/K head size of 128")
            norm.forward = MethodType(_audio_qk_norm, norm)
