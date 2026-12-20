"""Evaluate complete vLLM pooling requests in the released Jev checkpoint's order."""

import torch
from torch.nn import functional as F

from .vllm_delta import _jev_prefill_delta_rule
from .vllm_reference_ops import (
    attention_forward,
    grouped_experts_forward,
    legacy_lastdim_mean,
    legacy_lastdim_sum,
    shared_expert_forward,
)


def _rms_norm(module, hidden):
    value = hidden.float()
    variance = legacy_lastdim_mean(value.pow(2), keepdim=True)
    normalized = value * torch.rsqrt(variance + module.variance_epsilon)
    return (normalized * (1.0 + module.weight.float())).to(hidden.dtype)


def _gated_delta_net(module, hidden):
    batch, length, _ = hidden.shape
    qkv_weight, z_weight = module.in_proj_qkvz.weight.split(
        (2 * module.key_dim + module.value_dim, module.value_dim), dim=0
    )
    b_weight, a_weight = module.in_proj_ba.weight.chunk(2, dim=0)
    qkv = F.linear(hidden, qkv_weight)
    gate = F.linear(hidden, z_weight)
    beta = F.linear(hidden, b_weight).sigmoid()
    a = F.linear(hidden, a_weight)
    decay = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)

    weight = module.conv1d.weight
    convolved = F.conv1d(
        qkv.transpose(1, 2), weight, module.conv1d.bias,
        padding=weight.size(-1) - 1, groups=weight.size(0),
    )
    mixed = F.silu(convolved[:, :, :length]).transpose(1, 2)
    q, k, v = mixed.split((module.key_dim, module.key_dim, module.value_dim), dim=-1)
    q = q.reshape(batch, length, -1, module.head_k_dim)
    k = k.reshape(batch, length, -1, module.head_k_dim)
    v = v.reshape(batch, length, -1, module.head_v_dim)
    repeats = module.num_v_heads // module.num_k_heads
    if repeats > 1:
        q = q.repeat_interleave(repeats, dim=2)
        k = k.repeat_interleave(repeats, dim=2)
    q = q * torch.rsqrt(legacy_lastdim_sum(q * q, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(legacy_lastdim_sum(k * k, keepdim=True) + 1e-6)
    state, _ = _jev_prefill_delta_rule(q, k, v, decay, beta)

    value = state.reshape(-1, module.head_v_dim).float()
    variance = legacy_lastdim_mean(value.square(), keepdim=True)
    normalized = value * torch.rsqrt(variance + module.norm.eps)
    gated = normalized * module.norm.weight.float() * F.silu(gate.reshape_as(value).float())
    return F.linear(gated.to(state.dtype).reshape(batch, length, -1), module.out_proj.weight)


def _moe(module, hidden):
    flat = hidden.reshape(-1, hidden.size(-1))
    shared = shared_expert_forward(module.shared_expert, flat)
    logits = F.linear(flat, module.gate.weight)
    weights, ids = F.softmax(logits, dim=-1, dtype=torch.float32).topk(module.top_k, dim=-1)
    weights = weights / legacy_lastdim_sum(weights, keepdim=True)
    routed = grouped_experts_forward(module.experts, flat, ids, weights)
    shared = F.linear(flat, module.shared_expert_gate.weight).sigmoid() * shared
    return (routed + shared).reshape_as(hidden)


def _prefill(backbone, tokens, positions):
    hidden = tokens.unsqueeze(0)
    for layer in backbone.layers:
        normalized = _rms_norm(layer.input_layernorm, hidden)
        if layer.layer_type == "linear_attention":
            attended = _gated_delta_net(layer.linear_attn, normalized)
        else:
            attended = attention_forward(layer.self_attn, normalized[0], positions).unsqueeze(0)
        hidden = hidden + attended
        normalized = _rms_norm(layer.post_attention_layernorm, hidden)
        if hasattr(layer.mlp, "experts"):
            hidden = hidden + _moe(layer.mlp, normalized)
        else:
            hidden = hidden + shared_expert_forward(layer.mlp, normalized)
    return _rms_norm(backbone.norm, hidden)[0]


def _request_spans(metadata, positions):
    num_tokens = positions.numel()
    # The full-attention layers expose both cumulative query offsets and the
    # corresponding total sequence lengths. Hybrid GDN metadata is different.
    for layer in metadata.values():
        starts = getattr(layer, "query_start_loc", None)
        lengths = getattr(layer, "seq_lens", None)
        if starts is not None and lengths is not None:
            break
    else:
        # FlashInfer does not expose total sequence lengths directly. Every Jev
        # backbone also has GDN layers, whose non-speculative offsets cover the
        # same scheduler batch. A cached or resumed prefix starts above zero.
        for layer in metadata.values():
            starts = getattr(layer, "non_spec_query_start_loc", None)
            if starts is not None and layer.num_spec_decodes == 0:
                break
        else:
            raise ValueError("Jev reference pooling requires vLLM request boundaries")
        lengths = None
    offsets = starts.tolist()
    if (not offsets or offsets[0] != 0 or offsets[-1] != num_tokens
            or any(end <= start for start, end in zip(offsets, offsets[1:]))):
        raise ValueError("Invalid packed token boundaries for Jev reference pooling")
    if lengths is not None:
        sizes = [end - start for start, end in zip(offsets, offsets[1:])]
        complete = sizes == lengths.tolist()
    else:
        complete = not positions.index_select(0, starts[:-1].long()).any().item()
    if not complete:
        raise ValueError("Jev reference pooling requires every complete uncached prefix")
    return zip(offsets, offsets[1:])


def _validate_config(config):
    model, scheduler = config.model_config, config.scheduler_config
    budget = scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens
    if (scheduler.enable_chunked_prefill or budget < model.max_model_len
            or 0 < scheduler.long_prefill_token_threshold < model.max_model_len):
        raise ValueError("Jev reference pooling requires a scheduler budget for complete prefixes")
    if config.cache_config.enable_prefix_caching or config.kv_transfer_config is not None:
        raise ValueError("Jev reference pooling requires uncached requests")
    parallel = config.parallel_config
    if (not model.enforce_eager or parallel.enable_dbo or parallel.data_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or config.speculative_config is not None):
        raise ValueError("Jev reference pooling requires single-device eager prefill")
    if model.dtype != torch.bfloat16 or torch.get_float32_matmul_precision() != "highest":
        raise ValueError("Jev reference pooling requires BF16 weights and IEEE FP32 matmuls")


def __getattr__(name):
    # FunASR discovers all model modules even when vLLM is not installed.
    if name != "JevReferenceTextForPooling":
        raise AttributeError(name)
    from vllm.forward_context import get_forward_context
    from .vllm_text import JevTextForPooling

    class JevReferenceTextForPooling(JevTextForPooling):
        def __init__(self, *, vllm_config, prefix=""):
            _validate_config(vllm_config)
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            self._max_prefix = vllm_config.model_config.max_model_len

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
            tokens = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            if positions.ndim != 1 or positions.shape[0] != tokens.shape[0]:
                raise ValueError("Jev reference pooling requires one position per packed token")
            metadata = get_forward_context().attn_metadata
            if metadata is None:
                # vLLM profiles with a packed synthetic input and no attention
                # metadata. Execute the longest legal prefix first so vLLM
                # observes the real activation and operator workspace peak.
                spans = ((i, min(i + self._max_prefix, len(tokens)))
                         for i in range(0, len(tokens), self._max_prefix))
            else:
                spans = _request_spans(metadata, positions)
            result = torch.empty_like(tokens)
            for start, end in spans:
                result[start:end] = _prefill(self.model, tokens[start:end], positions[start:end])
            return result

    globals()[name] = JevReferenceTextForPooling
    return JevReferenceTextForPooling
