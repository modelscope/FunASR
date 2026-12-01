"""Jev audio/decision modules and text-only checkpoint preparation for vLLM."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _weight_map(root):
    from safetensors import safe_open

    index = root / "model.safetensors.index.json"
    if index.is_file():
        weights = json.loads(index.read_bytes())["weight_map"]
    else:
        with safe_open(root / "model.safetensors", framework="pt") as file:
            weights = dict.fromkeys(file.keys(), "model.safetensors")
    if any(Path(name).name != name or not name.endswith(".safetensors") for name in weights.values()):
        raise ValueError("Invalid Jev checkpoint shard name")
    return weights


def _language_prefix(variant):
    return "language_model." if variant == "tiny" else "language_model.model."


def _cache_ready(cache):
    proof = cache / "split.json"
    try:
        files = json.loads(proof.read_bytes())["sizes"]
    except (OSError, ValueError, TypeError, KeyError):
        return False
    if not isinstance(files, dict) or not {"config.json", "model.safetensors.index.json"} <= files.keys():
        return False
    return all(Path(k).name == k and (cache / k).is_file() and (cache / k).stat().st_size == v
               for k, v in files.items())


def prepare_jev_backbone(checkpoint, *, cache_dir=None):
    """Publish a reusable standalone text checkpoint, preserving original tensor values."""
    import fcntl
    from safetensors import safe_open
    from safetensors.torch import save_file
    from qwen_audio_jev.hf_runner import inspect_hf_checkpoint
    from .vllm_text import build_jev_vllm_text_config

    info = inspect_hf_checkpoint(checkpoint)
    root = Path(info["path"])
    cfg = json.loads((root / "config.json").read_bytes())
    variant = "tiny" if info["variant"].endswith("-tiny") else "base"
    config = build_jev_vllm_text_config(cfg["text_config"], variant)
    tokenizer_files = [root / name for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                       "merges.txt", "added_tokens.json", "special_tokens_map.json", "chat_template.jinja")
                       if (root / name).is_file()]
    fingerprint = json.dumps([1, str(root), info["stat_sha256"], config,
                              [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in tokenizer_files]],
                             sort_keys=True).encode()
    cache_root = (Path(cache_dir) if cache_dir is not None else
                  Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "funasr" / "jev-backbone")
    cache_root = cache_root.expanduser().resolve()
    if cache_root == root or root in cache_root.parents:
        raise ValueError("The Jev backbone cache must be outside the source checkpoint")
    cache_root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(fingerprint).hexdigest()
    target = cache_root / key
    with (cache_root / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _cache_ready(target):
            return target
        prefix = _language_prefix(variant)
        by_shard = {}
        for name, shard in _weight_map(root).items():
            if name.startswith(prefix):
                by_shard.setdefault(shard, {})[name] = "model." + name[len(prefix):]
        if not by_shard:
            raise ValueError("Jev checkpoint contains no language model weights")
        with tempfile.TemporaryDirectory(dir=cache_root, prefix=key + ".") as temporary:
            staging = Path(temporary) / "model"
            staging.mkdir()
            weight_map, total = {}, 0
            for i, (shard, names) in enumerate(sorted(by_shard.items()), 1):
                filename = f"model-{i:05d}-of-{len(by_shard):05d}.safetensors"
                with safe_open(root / shard, framework="pt") as source:
                    tensors = {mapped: source.get_tensor(old) for old, mapped in names.items()}
                    total += sum(t.numel() * t.element_size() for t in tensors.values())
                    save_file(tensors, staging / filename, metadata={"format": "pt"})
                    del tensors
                weight_map.update(dict.fromkeys(names.values(), filename))
            if "model.embed_tokens.weight" not in weight_map or "model.norm.weight" not in weight_map:
                raise ValueError("Incomplete Jev text backbone")
            (staging / "config.json").write_text(json.dumps(config, indent=2))
            (staging / "model.safetensors.index.json").write_text(json.dumps(
                {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
            for source in tokenizer_files:
                shutil.copyfile(source, staging / source.name)
            sizes = {f.name: f.stat().st_size for f in staging.iterdir()}
            (staging / "split.json").write_text(json.dumps({"source": str(root), "sizes": sizes}))
            if target.exists():
                target.rename(Path(temporary) / "incomplete")
            staging.rename(target)
    return target


@dataclass
class PreparedJevRequest:
    prompt_embeds: torch.Tensor
    input_ids: list
    positions: list
    request: dict
    bundle: dict
    samples: int | None


class JevSplitFrontend:
    """Load only official audio modules, token embeddings and decision heads."""

    def __init__(self, checkpoint, *, device, dtype, seq_length=2048):
        import torch
        from safetensors import safe_open
        from qwen_audio_jev import JevConfig, JevProcessor
        from qwen_audio_jev.hf.audio_jev import JevAudioAdaptor, JevAudioEncoder, JevTinyAudioEncoder
        from qwen_audio_jev.hf.modeling_jev import JevDecisionHeads
        from funasr.frontends.whisper_frontend import WhisperFrontend
        from .vllm_heads import SingleMarkerProjection

        root = Path(checkpoint).expanduser().resolve()
        self.device = torch.device(device)
        self.dtype = (getattr(torch, "bfloat16" if dtype == "bf16" else dtype)
                      if isinstance(dtype, str) else dtype)
        self.config = JevConfig.from_pretrained(root, local_files_only=True)
        self.processor = JevProcessor.from_pretrained(root, max_length=seq_length)
        self.processor.frontend = WhisperFrontend(n_mels=128, do_pad_trim=False,
                                                  filters_path=str(self.processor.mel_filters_path))
        config = self.config
        encoder = JevTinyAudioEncoder if config.variant == "tiny" else JevAudioEncoder
        self.audio_encoder = encoder(config.audio_config)
        if config.variant == "tiny":
            from .vllm_audio_norm import install_jev_audio_norm

            install_jev_audio_norm(self.audio_encoder)
        self.audio_adaptor = JevAudioAdaptor(config.audio_config, config.hidden_size)
        self.decision_heads = JevDecisionHeads(config)
        # The release adds the choice bias to the FP32 accumulator. Its smaller
        # score projection stores the BF16 dot product before adding its bias.
        self.decision_heads.choice = SingleMarkerProjection(self.decision_heads.choice, round_before_bias=False)
        self.decision_heads.score = SingleMarkerProjection(self.decision_heads.score, round_before_bias=True)
        modules = {"audio_encoder": self.audio_encoder, "audio_adaptor": self.audio_adaptor,
                   "jev_decision_head": self.decision_heads}
        weights = _weight_map(root)
        embedding_key = _language_prefix(config.variant) + "embed_tokens.weight"
        wanted = {prefix + "." + k for prefix, module in modules.items() for k in module.state_dict()}
        wanted.add(embedding_key)
        missing = wanted.difference(weights)
        if missing:
            raise ValueError("Missing Jev frontend weight: " + min(missing))
        shards = {}
        for name in wanted:
            shards.setdefault(weights[name], []).append(name)
        state = {}
        for shard, names in shards.items():
            with safe_open(root / shard, framework="pt") as file:
                state.update({k: file.get_tensor(k) for k in names})
        # Lookup on CPU avoids reserving another vocabulary-sized table on the GPU.
        embedding = state.pop(embedding_key)
        if tuple(embedding.shape) != (config.text_config.vocab_size, config.hidden_size):
            raise ValueError("Jev token embedding dimensions differ from the text configuration")
        self.embedding = torch.nn.Embedding.from_pretrained(embedding, freeze=True)
        for prefix, module in modules.items():
            params = {k: state.pop(prefix + "." + k).to(dtype=self.dtype) for k in module.state_dict()}
            module.load_state_dict(params, assign=True)
            # Retain FP32 rotary frequencies generated by the official encoder.
            module.eval().requires_grad_(False).to(device=self.device)

    def prepare(self, request, *, base_dir=None):
        import torch
        from qwen_audio_jev.hf.modeling_jev import JevForAudioDecision
        from qwen_audio_jev.hf.streaming_jev import streaming_inputs
        from qwen_audio_jev.protocol import bundle_for, normalize_request

        req = normalize_request(request, base_dir)
        streaming = req.get("streaming", False)
        if streaming and self.config.variant != "tiny":
            raise ValueError("Streaming requires the Jev-Tiny checkpoint")
        with torch.inference_mode():
            if streaming:
                inputs, samples = streaming_inputs(self.processor, req, pad_final_chunk=req.get("pad_final_chunk", False))
                positions = list(inputs.decision_positions)
            else:
                inputs, samples = self.processor(req), None
                positions = [inputs.decision_position]
            ids = inputs.input_ids[0]
            embeds = self.embedding(ids.clamp(min=0)).to(dtype=self.dtype).masked_fill((ids == -60)[:, None], 0)
            # This method uses only config.audio_config, audio_encoder and audio_adaptor.
            # vLLM disables cuDNN SDPA globally. Restore the HF backend choices only for the audio tower.
            attention = nullcontext()
            if self.device.type == "cuda":
                from torch.nn.attention import SDPBackend, sdpa_kernel

                attention = sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
                                         SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH], set_priority=True)
            with attention:
                acoustic = JevForAudioDecision.encode_audio(self, inputs.speech)
            for values, begin, length in zip(acoustic, inputs.feature_beg, inputs.fake_token_len, strict=True):
                if len(values) != length or not 0 <= begin <= len(ids) - length:
                    raise ValueError("Encoded Jev audio does not match its placeholder span")
                embeds[begin:begin + length] = values.to(embeds)
        bundle = bundle_for(req)
        bundle["checkpoint"] = {"variant": self.config.variant}
        return PreparedJevRequest(embeds.contiguous(), ids.tolist(), positions, req, bundle, samples)

    def finish(self, prepared, hidden_at_markers):
        import torch
        from qwen_audio_jev.hf.modeling_jev import JevModelOutput
        from qwen_audio_jev.hf.streaming_jev import probabilities_for
        from qwen_audio_jev.protocol import response_for, stream_response_for

        if tuple(hidden_at_markers.shape) != (len(prepared.positions), self.config.hidden_size):
            raise ValueError("vLLM decision hidden states have unexpected dimensions")
        streaming = prepared.samples is not None
        with torch.inference_mode():
            h = hidden_at_markers.to(device=self.device, dtype=self.dtype)
            if streaming:
                h = h.unsqueeze(0)
            heads = self.decision_heads
            result = JevModelOutput(choice_logits=heads.choice(h), noul_logits=heads.noul(h).squeeze(-1),
                                    score_logits=heads.score(h))
            req = prepared.request
            probabilities = probabilities_for(result, req["task"], len(req["criteria"]), streaming=streaming)
        if streaming:
            return stream_response_for(prepared.bundle, probabilities, prepared.samples)
        return response_for(prepared.bundle, probabilities)
