"""Complete-prefix contracts for Jev's reference-precision vLLM runner."""

from types import SimpleNamespace

import pytest
import torch

from funasr.models.qwen_audio_jev.vllm_reference import _request_spans, _validate_config


def test_request_spans_cover_exactly_the_real_tokens():
    positions = torch.tensor([0, 1, 2, 0, 1])
    full = SimpleNamespace(query_start_loc=torch.tensor([0, 3, 5]), seq_lens=torch.tensor([3, 2]))
    assert list(_request_spans({"layer": full}, positions)) == [(0, 3), (3, 5)]
    full.seq_lens[1] = 3
    with pytest.raises(ValueError, match="complete uncached"):
        _request_spans({"layer": full}, positions)
    full.query_start_loc[-1] = 4
    with pytest.raises(ValueError, match="boundaries"):
        _request_spans({"layer": full}, positions)


def test_gdn_boundaries_with_singleton_requests_and_variable_lengths():
    positions = torch.tensor([0, 0, 1, 2])
    gdn = SimpleNamespace(non_spec_query_start_loc=torch.tensor([0, 1, 4]), num_spec_decodes=0)
    assert list(_request_spans({"layer": gdn}, positions)) == [(0, 1), (1, 4)]
    positions[1] = 4
    with pytest.raises(ValueError, match="complete uncached"):
        _request_spans({"layer": gdn}, positions)
    gdn.num_spec_decodes = 1
    with pytest.raises(ValueError, match="boundaries"):
        _request_spans({"layer": gdn}, positions)


@pytest.mark.parametrize(
    "field,value",
    [("enable_chunked_prefill", True), ("max_num_scheduled_tokens", 8),
     ("max_num_batched_tokens", 8), ("long_prefill_token_threshold", 8)],
)
def test_scheduler_rejects_partial_prefixes_before_loading_weights(field, value):
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True, max_model_len=16, dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False, max_num_scheduled_tokens=None,
                                         max_num_batched_tokens=16, long_prefill_token_threshold=0),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        kv_transfer_config=None, speculative_config=None,
        parallel_config=SimpleNamespace(enable_dbo=False, data_parallel_size=1,
                                        prefill_context_parallel_size=1),
    )
    setattr(config.scheduler_config, field, value)
    with pytest.raises(ValueError, match="scheduler budget"):
        _validate_config(config)


def test_profile_and_live_forward_evaluate_the_entire_input():
    pytest.importorskip("vllm")
    from vllm.forward_context import ForwardContext, override_forward_context
    from funasr.models.qwen_audio_jev.vllm_reference import JevReferenceTextForPooling, _prefill

    # Use real eager RMS operations on both the profile and live runner paths.
    # Give each token a distinct value so any zero return or missing tail fails.
    runner = JevReferenceTextForPooling.__new__(JevReferenceTextForPooling)
    torch.nn.Module.__init__(runner)
    runner._max_prefix = 3
    runner.model = torch.nn.Module()
    runner.model.layers = torch.nn.ModuleList()
    runner.model.norm = torch.nn.Module()
    runner.model.norm.variance_epsilon = 1e-6
    runner.model.norm.weight = torch.nn.Parameter(torch.zeros(8))
    hidden = torch.arange(1, 41).reshape(5, 8).bfloat16()
    positions = torch.tensor([0, 1, 2, 0, 1])
    meta = SimpleNamespace(seq_lens=torch.tensor([3, 2]), query_start_loc=torch.tensor([0, 3, 5]))
    with torch.inference_mode():
        expected = torch.cat([_prefill(runner.model, hidden[:3], positions[:3]),
                              _prefill(runner.model, hidden[3:], positions[3:])])
        for metadata in (None, {"attention": meta}):
            context = ForwardContext(no_compile_layers={}, attn_metadata=metadata, slot_mapping={})
            with override_forward_context(context):
                actual = runner(None, positions, inputs_embeds=hidden)
                with pytest.raises(ValueError, match="one position"):
                    runner(None, positions[:-1], inputs_embeds=hidden)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("n", [1, 63, 65, 149])
@pytest.mark.parametrize("value_heads", [2, 4])
def test_gdn_cpu_matches_hf_complete_prefix(n, value_heads):
    pytest.importorskip("qwen_audio_jev")
    pytest.importorskip("transformers.models.qwen3_5")
    from funasr.models.qwen_audio_jev.vllm_reference import _gated_delta_net
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, torch_chunk_gated_delta_rule
    from qwen_audio_jev.hf.modeling_jev import JevGatedRMSNorm

    rng = torch.Generator().manual_seed(671)
    config = Qwen3_5TextConfig(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=32, linear_num_key_heads=2, linear_num_value_heads=value_heads, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(671)
        ref = Qwen3_5GatedDeltaNet(config, 0)
    ref.norm = JevGatedRMSNorm(config.linear_value_head_dim, config.rms_norm_eps)
    ref.causal_conv1d_fn = None
    ref.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
    ref.to(torch.bfloat16).eval()
    with torch.inference_mode():
        ref.A_log.copy_(torch.arange(1, value_heads + 1).float().log())
        ref.dt_bias.fill_(1)
        m = SimpleNamespace(
            in_proj_qkvz=SimpleNamespace(weight=torch.cat([ref.in_proj_qkv.weight, ref.in_proj_z.weight])),
            in_proj_ba=SimpleNamespace(weight=torch.cat([ref.in_proj_b.weight, ref.in_proj_a.weight])),
            out_proj=ref.out_proj, norm=ref.norm, dt_bias=ref.dt_bias, A_log=ref.A_log,
            conv1d=ref.conv1d, key_dim=ref.key_dim, value_dim=ref.value_dim, num_k_heads=ref.num_k_heads,
            num_v_heads=ref.num_v_heads, head_k_dim=ref.head_k_dim, head_v_dim=ref.head_v_dim,
        )
        x = torch.randn(1, n, 64, generator=rng).bfloat16()
        expected = ref(x)
        actual = _gated_delta_net(m, x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
