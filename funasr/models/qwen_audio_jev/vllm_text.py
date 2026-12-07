"""Qwen-Audio-Jev text-only pooling backbone for the released vLLM 0.19.1 API."""
from copy import deepcopy

from funasr_jev_vllm_plugin import register_jev_vllm_text

__all__ = ["build_jev_vllm_text_config", "register_jev_vllm_text"]


def build_jev_vllm_text_config(text_config, variant):
    """Convert the released text config for one-dimensional, precomputed audio embeddings."""
    types = {"tiny": "qwen3_5_text", "base": "qwen3_5_moe_text"}
    if variant not in types or text_config.get("model_type") != types[variant]:
        raise ValueError("Jev variant does not match its text backbone")
    config = deepcopy(text_config)
    config["architectures"] = ["JevTextForPooling"]
    rope = config.get("rope_parameters", {})
    if "mrope_section" in rope:
        if rope.get("rope_type", "default") != "default":
            raise ValueError("Unsupported Jev rotary configuration")
        # HF's text decoder broadcasts one arange to T/H/W. Interleaving therefore
        # selects the same frequency at every index; keep theta and rotary fraction.
        rope.pop("mrope_section")
        rope.pop("mrope_interleaved", None)
    return config


def jev_gated_rms_norm(x, gate, weight, eps):
    import torch

    value = x.float()
    value = value * (value.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (value * weight.float() * torch.nn.functional.silu(gate.float())).to(x.dtype)


def __getattr__(name):
    if name != "JevTextForPooling":
        raise AttributeError(name)
    model_cls = _build_model_class()
    globals()[name] = model_cls
    return model_cls


def _build_model_class():
    # FunASR discovers modules eagerly. Only vLLM's model registry needs these imports.
    import torch
    from torch import nn
    from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_embed
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.model_executor.models import qwen3_5 as qwen
    from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
    from vllm.model_executor.models.interfaces_base import default_pooling_type

    class GatedNorm(nn.Module):
        def __init__(self, weight, eps):
            super().__init__()
            self.weight = weight
            self.eps = eps

        def forward(self, x, gate):
            return jev_gated_rms_norm(x, gate, self.weight, self.eps)

    class RoutedExperts(nn.Module):
        def __init__(self, config):
            super().__init__()
            count = config.num_experts
            inner = config.moe_intermediate_size
            hidden = config.hidden_size
            self.gate_up_proj = nn.Parameter(torch.empty(count, 2 * inner, hidden))
            self.down_proj = nn.Parameter(torch.empty(count, hidden, inner))

        def forward(self, x, ids, scores):
            from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

            routes = ids.reshape(-1, 1).int()
            # Each routed expert produces its BF16 output before the FP32 weighted sum.
            output = fused_experts(
                x.repeat_interleave(ids.shape[1], dim=0), self.gate_up_proj, self.down_proj,
                torch.ones_like(routes, dtype=torch.float32), routes,
            )
            return (output.view(*ids.shape, -1).float() * scores.unsqueeze(-1)).sum(1).to(x.dtype)

    class SparseMLP(nn.Module):
        def __init__(self, c, prefix):
            super().__init__()
            self.gate = nn.Linear(c.hidden_size, c.num_experts, bias=False)
            self.top_k = c.num_experts_per_tok
            self.experts = RoutedExperts(c)
            self.shared_expert = qwen.Qwen3NextMLP(
                hidden_size=c.hidden_size, intermediate_size=c.shared_expert_intermediate_size,
                hidden_act=c.hidden_act, prefix=prefix + ".shared_expert",
            )
            self.shared_expert_gate = nn.Linear(c.hidden_size, 1, bias=False)

        def forward(self, x):
            scores, ids = self.gate(x).softmax(-1, dtype=torch.float32).topk(self.top_k)
            scores = scores / scores.sum(-1, keepdim=True)
            return self.experts(x, ids, scores) + self.shared_expert_gate(x).sigmoid() * self.shared_expert(x)

    class MoeLayer(nn.Module):
        forward = qwen.Qwen3_5DecoderLayer.forward

        def __init__(self, vc, layer_idx, prefix):
            super().__init__()
            c = vc.model_config.hf_text_config
            self.layer_type = c.layer_types[layer_idx]
            self.layer_idx = layer_idx
            self.layer_scale = getattr(c, "layer_scale", False)
            if self.layer_scale:
                raise ValueError("The released Jev MoE uses unscaled residual layers")
            if self.layer_type == "linear_attention":
                self.linear_attn = qwen.GatedDeltaNetAttention(
                    config=c, vllm_config=vc, prefix=prefix + ".linear_attn",
                    gqa_interleaved_layout=False, create_in_proj_qkvz=True,
                )
            elif self.layer_type == "full_attention":
                self.self_attn = qwen.Qwen3NextAttention(
                    c, model_config=vc.model_config, cache_config=vc.cache_config,
                    quant_config=None, prefix=prefix + ".self_attn",
                )
            else:
                raise ValueError(f"Unsupported Jev layer type: {self.layer_type}")
            self.input_layernorm = qwen.Qwen3_5RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
            self.post_attention_layernorm = qwen.Qwen3_5RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
            self.mlp = SparseMLP(c, prefix + ".mlp")

    class Backbone(nn.Module):
        def __init__(self, vc, prefix):
            super().__init__()
            self.config = c = vc.model_config.hf_text_config
            self.enable_lora = False
            self.embed_tokens = qwen.VocabParallelEmbedding(c.vocab_size, c.hidden_size)
            self.norm = qwen.Qwen3_5RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
            self.layers = nn.ModuleList()
            for i, layer_type in enumerate(c.layer_types):
                layer_name = f"{prefix}.layers.{i}"
                if c.model_type == "qwen3_5_moe_text":
                    layer = MoeLayer(vc, i, layer_name)
                else:
                    layer = qwen.Qwen3_5DecoderLayer(vc, layer_type=layer_type, prefix=layer_name)
                if layer_type == "linear_attention":
                    layer.linear_attn.norm = GatedNorm(layer.linear_attn.norm.weight, c.rms_norm_eps)
                self.layers.append(layer)

        def get_expert_mapping(self):
            # The Jev checkpoint already stores each expert bank in a single tensor.
            return []

        def load_weights(self, weights):
            params = dict(self.named_parameters())
            loaded = set()

            def native_weights():
                for name, tensor in weights:
                    if ".mlp.experts." in name:
                        default_weight_loader(params[name], tensor)
                        loaded.add(name)
                    else:
                        yield name, tensor

            # Reuse vLLM's QKV, dense MLP and GDN projection packing.
            return qwen.Qwen3_5Model.load_weights(self, native_weights()) | loaded

        def forward(self, hidden, positions):
            residual = None
            for layer in self.layers:
                hidden, residual = layer(hidden_states=hidden, residual=residual, positions=positions)
            hidden, _ = self.norm(hidden, residual)
            return hidden

    @default_pooling_type(tok_pooling_type="ALL")
    class JevTextForPooling(nn.Module, HasInnerState, IsHybrid):
        is_pooling_model = True
        get_mamba_state_dtype_from_config = staticmethod(qwen.Qwen3_5ForConditionalGeneration.get_mamba_state_dtype_from_config)
        get_mamba_state_shape_from_config = staticmethod(qwen.Qwen3_5ForConditionalGeneration.get_mamba_state_shape_from_config)
        get_mamba_state_copy_func = staticmethod(qwen.Qwen3_5ForConditionalGeneration.get_mamba_state_copy_func)

        def __init__(self, *, vllm_config, prefix=""):
            super().__init__()
            pc = vllm_config.parallel_config
            if (pc.tensor_parallel_size != 1 or pc.pipeline_parallel_size != 1 or
                    pc.enable_expert_parallel or vllm_config.quant_config is not None or
                    vllm_config.lora_config is not None):
                raise ValueError("Jev split inference requires one unquantized GPU without LoRA")
            self.model = Backbone(vllm_config, qwen.maybe_prefix(prefix, "model"))
            self.pooler = pooler_for_token_embed(vllm_config.model_config.pooler_config)

        def embed_input_ids(self, input_ids):
            return self.model.embed_tokens(input_ids)

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
            hidden = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            return self.model(hidden, positions)

        def load_weights(self, weights):
            return qwen.AutoWeightsLoader(self).load_weights(weights)

    return JevTextForPooling
