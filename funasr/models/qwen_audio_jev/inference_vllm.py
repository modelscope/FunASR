"""FunASR split inference for Qwen-Audio-Jev and Jev-Tiny."""

from threading import Lock

import torch


class JevVLLMEngine:
    """Run the Jev audio tower and decision heads around a vLLM text backbone."""

    def __init__(
        self, model_dir, device="cuda:0", dtype="bf16", tensor_parallel_size=1,
        gpu_memory_utilization=0.8, max_model_len=4096, enforce_eager=True,
        backbone_cache_dir=None, jev_precision="reference", **engine_kwargs,
    ):
        if dtype not in ("bf16", "bfloat16", torch.bfloat16):
            raise ValueError("Qwen-Audio-Jev requires BF16")
        if tensor_parallel_size != 1 or engine_kwargs.get("pipeline_parallel_size", 1) != 1:
            raise ValueError("Qwen-Audio-Jev requires tensor and pipeline parallel size 1")
        if device not in ("cuda", "cuda:0") or torch.cuda.device_count() != 1:
            raise ValueError("Qwen-Audio-Jev requires exactly one visible CUDA GPU; select cuda:0")

        if jev_precision not in ("reference", "native"):
            raise ValueError("jev_precision must be 'reference' or 'native'")
        if jev_precision == "reference":
            if not enforce_eager or engine_kwargs.get("enable_prefix_caching") or engine_kwargs.get("enable_chunked_prefill"):
                raise ValueError("Jev reference precision requires eager execution with complete uncached prefixes")
            budget = engine_kwargs.get("max_num_batched_tokens")
            if budget is None:
                engine_kwargs["max_num_batched_tokens"] = max_model_len
            elif budget < max_model_len:
                raise ValueError("max_num_batched_tokens must cover max_model_len for Jev reference precision")
            engine_kwargs["enable_prefix_caching"] = False
            engine_kwargs["enable_chunked_prefill"] = False
            overrides = engine_kwargs.get("hf_overrides")
            if overrides is None:
                overrides = {}
            if not isinstance(overrides, dict) or "architectures" in overrides:
                raise ValueError("Jev reference precision selects the text pooling architecture")
            engine_kwargs["hf_overrides"] = {**overrides, "architectures": ["JevReferenceTextForPooling"]}

        from vllm import LLM, PoolingParams
        from vllm.config import PoolerConfig

        from .split_jev import JevSplitFrontend, prepare_jev_backbone
        from .vllm_text import register_jev_vllm_text

        backbone = prepare_jev_backbone(model_dir, cache_dir=backbone_cache_dir)
        self.frontend = JevSplitFrontend(model_dir, device=device, dtype=torch.bfloat16,
                                         seq_length=max_model_len)
        register_jev_vllm_text()
        engine_kwargs.setdefault("enable_prefix_caching", False)
        engine_kwargs.setdefault("gdn_prefill_backend", "triton")
        self.vllm_engine = LLM(
            model=str(backbone), runner="pooling", enable_prompt_embeds=True,
            dtype="bfloat16", tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
            enforce_eager=enforce_eager, skip_tokenizer_init=True,
            pooler_config=PoolerConfig(task="token_embed", tok_pooling_type="ALL",
                                       use_activation=False), **engine_kwargs,
        )
        self.max_num_seqs = self.vllm_engine.llm_engine.vllm_config.scheduler_config.max_num_seqs
        self.pooling_params = PoolingParams(use_activation=False)
        self.jev_precision = jev_precision
        self._lock = Lock()

    def streaming_session(self, **question):
        """Open a live Jev-Tiny session on this native-precision engine."""
        if self.frontend.config.variant != "tiny" or self.jev_precision != "native":
            raise ValueError("Live vLLM sessions require Jev-Tiny and jev_precision='native'")
        if self.vllm_engine.llm_engine.vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Live Jev-Tiny pooling requires enable_prefix_caching=False")
        from .vllm_streaming import open_session

        return open_session(self, **question)

    @torch.inference_mode()
    def generate(self, inputs, *, jev_base_dir=None, batch_size=None, key=None):
        """Return one keyed decision per request, preserving request order."""
        requests = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        if not requests or not all(isinstance(request, dict) for request in requests):
            raise ValueError("Pass a Jev decision request dictionary or a nonempty list of dictionaries")
        if batch_size is None:
            batch_size = self.max_num_seqs
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        batch_size = min(batch_size, self.max_num_seqs)
        if key is None:
            keys = [f"sample_{idx}" for idx in range(len(requests))]
        elif isinstance(key, str):
            keys = [key]
        elif isinstance(key, (list, tuple)):
            keys = list(key)
        else:
            raise ValueError("Pass one string key per Jev request")
        if len(keys) != len(requests) or not all(isinstance(name, str) for name in keys):
            raise ValueError("Pass one string key per Jev request")

        results = []
        with self._lock:
            for start in range(0, len(requests), batch_size):
                prepared = [
                    self.frontend.prepare(req, base_dir=jev_base_dir)
                    for req in requests[start:start + batch_size]
                ]
                outputs = self.vllm_engine.encode(
                    [{"prompt_embeds": item.prompt_embeds} for item in prepared],
                    pooling_params=self.pooling_params, pooling_task="token_embed", use_tqdm=False,
                )
                for offset, (item, output) in enumerate(zip(prepared, outputs, strict=True)):
                    hidden = output.outputs.data
                    if hidden.shape != item.prompt_embeds.shape:
                        raise ValueError(f"Unexpected Jev token hidden state shape {tuple(hidden.shape)}")
                    decision = self.frontend.finish(item, hidden[item.positions])
                    results.append({"key": keys[start + offset], "decision": decision})
        return results
