"""CPU checks for the Qwen-Audio-Jev split text backbone."""
import copy
import importlib.util

import pytest


def test_text_config_preserves_released_frequencies():
    from funasr.models.qwen_audio_jev.vllm_text import build_jev_vllm_text_config

    rope = {"rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25,
            "mrope_interleaved": True, "mrope_section": [11, 11, 10]}
    text = {"model_type": "qwen3_5_text", "rope_parameters": rope, "head_dim": 256}
    original = copy.deepcopy(text)
    config = build_jev_vllm_text_config(text, "tiny")
    assert text == original
    assert config["architectures"] == ["JevTextForPooling"]
    assert config["rope_parameters"] == {k: v for k, v in rope.items() if not k.startswith("mrope")}
    base = {"model_type": "qwen3_5_moe_text", "rope_parameters": config["rope_parameters"]}
    assert build_jev_vllm_text_config(base, "base")["rope_parameters"] == base["rope_parameters"]
    with pytest.raises(ValueError, match="variant"):
        build_jev_vllm_text_config(text, "base")


@pytest.mark.skipif(importlib.util.find_spec("vllm") is None, reason="requires vLLM")
def test_tiny_split_rotates_identical_axes_like_hf():
    import torch
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextRotaryEmbedding,
        apply_rotary_pos_emb,
    )
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import get_rope

    from funasr.models.qwen_audio_jev.vllm_text import build_jev_vllm_text_config

    head = 256
    rope = {"rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25,
            "mrope_interleaved": True, "mrope_section": [11, 11, 10]}
    config = Qwen3_5TextConfig(head_dim=head, rope_parameters=rope, max_position_embeddings=4096)
    normalized = build_jev_vllm_text_config(config.to_dict(), "tiny")
    times = torch.tensor([0, 1, 31, 127, 160, 511, 2047])
    rng = torch.Generator().manual_seed(714)
    q, k = (torch.randn(len(times), 2, head, generator=rng) for _ in range(2))
    hf = Qwen3_5TextRotaryEmbedding(config)
    cos, sin = hf(q, times[None, None, :].expand(3, 1, -1))
    expected = apply_rotary_pos_emb(q.transpose(0, 1)[None], k.transpose(0, 1)[None], cos, sin)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        native = get_rope(head, max_position=4096, rope_parameters=normalized["rope_parameters"])
        actual = native.forward_native(times, q.flatten(1), k.flatten(1))
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.view_as(q), reference[0].transpose(0, 1), atol=2e-5, rtol=2e-5)


def test_gdn_gate_follows_float32_then_cast():
    import torch
    from funasr.models.qwen_audio_jev.vllm_text import jev_gated_rms_norm

    rng = torch.Generator().manual_seed(81)
    x, gate = (torch.randn(9, 16, generator=rng).bfloat16() for _ in range(2))
    weight = torch.randn(16, generator=rng).bfloat16()
    expected = x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    expected = (expected * weight.float() * torch.nn.functional.silu(gate.float())).to(x.dtype)
    torch.testing.assert_close(jev_gated_rms_norm(x, gate, weight, 1e-6), expected, rtol=0, atol=0)
