"""Complete-prefix Jev operators with the arithmetic order of its released checkpoints."""

from contextlib import nullcontext

import torch
from torch.nn import functional as F


def _floor_pow2(n):
    return 1 << (n.bit_length() - 1)


def _row_plan(x):
    width = x.size(-1)
    if width <= 0 or width > 2048 or (width > 2 and width % 4):
        raise ValueError(f"Unsupported Jev hidden width {width}")
    rows = x.numel() // width
    stride = x.stride(-1)
    # TensorIterator orders the non-reduced axes by its contiguous output.
    # A transposed convolution can have its smallest input stride on the time
    # axis even though the head axis is the first output axis in the iterator.
    axes = [(s, n) for n, s in reversed(tuple(zip(x.shape[:-1], x.stride()[:-1]))) if n > 1]
    if not axes or stride < axes[0][0]:
        vector = stride == 1 and width > 128
        elems = 4 if vector else 1
        # Model operations allocate aligned squared activations or top-k weights.
        if vector and (x.storage_offset() % 4 or any(s % 4 for s, _ in axes)):
            raise ValueError("Unaligned Jev last-axis input")
        dim0 = _floor_pow2(width // elems)
        dimx = min(32, dim0)
        dimy = min(512 // dimx, _floor_pow2(max(rows, 1)))
        dimx = min(dim0, 512 // dimy)
        values_per_thread = (width + dimx - 1) // dimx
    else:
        # Output vector loads may let several CUDA warps cooperate on one row.
        elems = 1
        if axes[0][0] == 1:
            span = 1
            for s, n in axes:
                if s != span or s >= stride:
                    break
                span *= n
            alignment = span | stride | x.storage_offset()
            for s, _ in axes:
                if s >= span:
                    alignment |= s
            elems = 4 if alignment % 4 == 0 else 2 if alignment % 2 == 0 else 1
        dim0 = _floor_pow2(max(1, rows // elems))
        dimx = min(dim0, 32)
        dimy = min(512 // (elems * dimx), _floor_pow2(width))
        # x lanes run distinct outputs in this layout. Only block-y reduces input.
        dimx = 1
        vector = False
        values_per_thread = width
    lanes = dimx * dimy if values_per_thread >= min(dimy * 16, 256) else dimx
    return vector, dimx, lanes


def _cpu_reduce(x, mean, plan):
    width = x.size(-1)
    vector, dimx, lanes = plan
    value = x.float()
    # Load registers in old ATen order. Only incomplete vector blocks need padding.
    padding = -width % (4 * lanes)
    if padding:
        value = F.pad(value, (0, padding))
    if vector:
        blocks = value.reshape(*x.shape[:-1], -1, lanes, 4)
    else:
        blocks = value.reshape(*x.shape[:-1], -1, 4, lanes).transpose(-1, -2)
    first, *rest = blocks.unbind(-3)
    for block in rest:
        first = first + block
    a, b, c, d = first.unbind(-1)
    value = ((a + b) + c) + d
    # Reduce upper lanes (block y then high x) before the old adjacent-pair warp.
    while value.size(-1) > min(dimx, 32):
        lo, hi = value.chunk(2, dim=-1)
        value = lo + hi
    while value.size(-1) > 1:
        value = value[..., ::2] + value[..., 1::2]
    if mean:
        value = value * (1.0 / width)
    value = value.to(x.dtype)
    # Match the contiguous output of the CUDA row kernel.
    return value.squeeze(-1).contiguous()


def _cuda_reduce(x, mean, plan):
    from .vllm_reference_triton import get_row_kernel

    width = x.size(-1)
    rows = x.numel() // width
    vector, dimx, lanes = plan
    result = x.new_empty(x.shape[:-1])
    # Merge naturally consecutive leading axes, retaining Q/K head permutations
    # without a contiguous copy. Released operators need at most two such axes.
    axes = []
    for n, stride in zip(x.shape[:-1], x.stride()[:-1]):
        if n == 1:
            continue
        if axes and axes[-1][1] == n * stride:
            axes[-1] = (axes[-1][0] * n, stride)
        else:
            axes.append((n, stride))
    if len(axes) > 2:
        raise ValueError("Unsupported Jev row layout")
    inner, stride = axes[-1] if axes else (1, width)
    outer_stride = axes[0][1] if len(axes) == 2 else 0
    get_row_kernel()[(rows,)](
        x,
        result,
        stride,
        inner,
        outer_stride,
        x.stride(-1),
        width,
        lanes,
        dimx,
        vector,
        1.0 / width if mean else 1.0,
        num_warps=max(1, min(4, lanes // 32)),
        enable_fp_fusion=False,
    )

    return result


def _reduce(x, mean, keepdim):
    if not x.numel():
        result = x.new_empty(x.shape[:-1])
    else:
        plan = _row_plan(x)
        result = _cuda_reduce(x, mean, plan) if x.is_cuda else _cpu_reduce(x, mean, plan)
    return result.unsqueeze(-1) if keepdim else result


def legacy_lastdim_sum(x, *, keepdim=False):
    """Sum using the FP32 addition and rounding order of the released torch 2.8 CUDA model."""
    return _reduce(x, False, keepdim)


def legacy_lastdim_mean(x, *, keepdim=False):
    """Average using the FP32 addition and rounding order of the released torch 2.8 CUDA model."""
    return _reduce(x, True, keepdim)


def _group_mm(x, weights, ends):
    """Match the torch 2.8 per-expert mm path, including its out= storage layout."""
    result = x.new_zeros(x.size(0), weights.size(1))
    start = 0
    for expert, end in enumerate(ends):
        if end != start:
            torch.mm(x[start:end], weights[expert].t(), out=result[start:end])
            start = end
    return result


def grouped_experts_forward(module, x, ids, scores):
    """Evaluate released BF16 expert banks on a single request; scores are FP32."""
    tokens, width = x.shape
    top_k = ids.size(-1)
    expert_count = module.gate_up_proj.size(0)
    flat_ids = ids.reshape(-1)
    order = flat_ids.argsort()
    flat_rows = torch.arange(tokens, device=x.device)[:, None].expand(-1, top_k).reshape(-1)
    # Keep the same row count and order inside each expert's matmul.
    sorted_x = x[flat_rows][order]
    counts = torch.bincount(flat_ids, minlength=expert_count)
    ends = counts.cumsum(0, dtype=torch.int32).tolist()
    gate, up = _group_mm(sorted_x, module.gate_up_proj, ends).chunk(2, dim=-1)
    down = _group_mm(F.silu(gate) * up, module.down_proj, ends)
    weighted = down * scores.reshape(-1)[order].unsqueeze(-1)
    return weighted[order.argsort()].view(tokens, top_k, width).sum(dim=1).to(x.dtype)


def shared_expert_forward(module, x):
    """Keep each BF16 shared-expert projection and its gate activation separate."""
    gate, up = module.gate_up_proj.weight.chunk(2, dim=0)
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), module.down_proj.weight)


def _rms_norm(x, weight, eps):
    value = x.float()
    normalized = value * torch.rsqrt(legacy_lastdim_mean(value.pow(2), keepdim=True) + eps)
    return (normalized * (1.0 + weight.float())).to(x.dtype)


def _rotary(x, cos, sin):
    rotating, other = x[..., : cos.size(-1)], x[..., cos.size(-1) :]
    lo, hi = rotating.chunk(2, dim=-1)
    return torch.cat((rotating * cos + torch.cat((-hi, lo), -1) * sin, other), -1)


def _position_embeddings(cfg, x, positions):
    params = cfg.rope_parameters
    width = int(cfg.head_dim * params.get("partial_rotary_factor", 1.0))
    # Every released Jev text position broadcasts to all three MRoPE axes.
    freq = 1.0 / (
        params["rope_theta"] ** (torch.arange(0, width, 2, device=x.device).float() / width)
    )
    angles = (
        freq[None, None, :, None].expand(3, 1, -1, 1)
        @ positions.reshape(1, 1, 1, -1).float().expand(3, 1, 1, -1)
    ).transpose(-2, -1)[0]
    angles = torch.cat((angles, angles), -1).unsqueeze(1)
    return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


def attention_forward(module, hidden, positions, *, backend=None):
    """Unpadded, one-request full attention; no decode KV or prefix is shared."""
    cfg = module.config
    head = cfg.head_dim
    q_width = cfg.num_attention_heads * head
    kv_width = cfg.num_key_value_heads * head
    q_w, k_w, v_w = module.qkv_proj.weight.split((2 * q_width, kv_width, kv_width), dim=0)
    x = hidden.unsqueeze(0)
    shape = (1, x.size(1), -1, head)
    qgate = F.linear(x, q_w).view(1, x.size(1), -1, 2 * head)
    q, gate = qgate.chunk(2, dim=-1)
    q = _rms_norm(q.reshape(shape), module.q_norm.weight, cfg.rms_norm_eps).transpose(1, 2)
    k = _rms_norm(F.linear(x, k_w).view(shape), module.k_norm.weight, cfg.rms_norm_eps).transpose(
        1, 2
    )
    v = F.linear(x, v_w).view(shape).transpose(1, 2)
    cos, sin = _position_embeddings(cfg, x, positions)
    q, k = _rotary(q, cos, sin), _rotary(k, cos, sin)
    context = nullcontext()
    if x.device.type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        choices = [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
        if backend is not None:
            choices = [getattr(SDPBackend, backend)]
        context = sdpa_kernel(choices, set_priority=True)
    with context:
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            scale=head**-0.5,
            is_causal=x.size(1) > 1,
            enable_gqa=True,
        )
    out = out.transpose(1, 2).contiguous().reshape(1, x.size(1), -1)
    return F.linear(out * gate.reshape(1, x.size(1), -1).sigmoid(), module.o_proj.weight)[0]
