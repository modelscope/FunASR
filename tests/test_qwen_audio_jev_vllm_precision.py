"""Compare the public split engine to a fresh run of the official Jev HF models.

Run this file with pytest from the FunASR/vLLM environment. To enable GPU tests,
set JEV_TEST_PARITY=1, JEV_TEST_HF_PYTHON to the Python executable in the Jev
reference environment (PyTorch 2.8, Transformers 5.3.0), JEV_TEST_EXAMPLES to
the official Qwen-Audio-Jev examples directory, and JEV_TEST_TINY_CHECKPOINT
and/or JEV_TEST_BASE_CHECKPOINT to the local published checkpoints. The two
environments must each have the official Jev SDK and FFmpeg installed.

The reference examples come from QwenAudio/Qwen-Audio-Jev at
d8b50fd5b5f68356b8e96b9e5b4386071ae21f39. The checkpoint revisions are
FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny at 63057b786f90c0faf5a98ffaa285e05c9bb76a5d
and FunAudioLLM/Qwen-Audio-3.1-Jev at b75807fcec42050ab711902df7d75e9ecf4c0f95.
If the reference environment needs a custom library path, set JEV_TEST_HF_LIBRARY_PATH.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


HEADS = ("choice", "noul", "score")
CASES = {
    "tiny": ("choice", "noul", "score", "streaming", "streaming_vad", "streaming_snr"),
    "base": ("choice", "noul", "score"),
}


def requests_for(variant, examples):
    return [
        {"audio": ["audios/choice.wav"], "question": "Is speech present?", "task": "noul",
         "streaming": True, "pad_final_chunk": True}
        if case == "streaming" else json.loads((examples / (case + ".json")).read_bytes())
        for case in CASES[variant]
    ]


def capture_reference(variant, checkpoint, examples, destination):
    import torch
    import transformers

    source = examples.parent / "src"
    if (source / "qwen_audio_jev/__init__.py").is_file():
        sys.path.insert(0, str(source))
    from qwen_audio_jev.hf.modeling_jev import JevForAudioDecision
    from qwen_audio_jev.hf.processing_jev import JevProcessor
    from qwen_audio_jev.hf.streaming_jev import probabilities_for, streaming_inputs
    from qwen_audio_jev.protocol import bundle_for, normalize_request, response_for, stream_response_for

    if torch.__version__.split(".")[:2] != ["2", "8"] or transformers.__version__ != "5.3.0":
        raise ValueError("Use the Jev reference environment with PyTorch 2.8 and Transformers 5.3.0")
    processor = JevProcessor.from_pretrained(checkpoint, trust_remote_code=False)
    model = JevForAudioDecision.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    for case, raw in zip(CASES[variant], requests_for(variant, examples)):
        req = normalize_request(raw, examples)
        stream = req.get("streaming", False)
        if stream:
            inputs, samples = streaming_inputs(processor, req, pad_final_chunk=req["pad_final_chunk"])
            positions = list(inputs.decision_positions)
        else:
            inputs, samples = processor(req), None
            positions = [inputs.decision_position]
        tensors = {}
        def save_prompt(_model, _args, kwargs):
            tensors["prompt"] = kwargs["inputs_embeds"][0].detach().cpu()
        hook = model._decoder.register_forward_pre_hook(save_prompt, with_kwargs=True)
        with torch.inference_mode():
            out = model(**inputs.to("cuda:0"))
        hook.remove()
        tensors["hidden"] = out.decision_state.detach().reshape(len(positions), -1).cpu()
        tensors.update({name: getattr(out, name + "_logits").detach().cpu() for name in HEADS})
        bundle = bundle_for(req)
        bundle["checkpoint"] = {"variant": "qwen-audio-3.1-jev" + ("-tiny" if variant == "tiny" else "")}
        probs = probabilities_for(out, req["task"], len(req["criteria"]), streaming=stream)
        decision = stream_response_for(bundle, probs, samples) if stream else response_for(bundle, probs)
        torch.save(tensors, destination / (case + ".pt"))
        (destination / (case + ".json")).write_text(json.dumps(
            {"positions": positions, "ids": inputs.input_ids[0].tolist(), "decision": decision}, allow_nan=False))


def require_same_bits(case, stage, tensor, reference):
    import torch

    value = tensor.detach().cpu().contiguous()
    reference = reference.contiguous()
    if stage == "hidden" and value.dtype == torch.float32 and reference.dtype == torch.bfloat16:
        # The vLLM pooling API can widen BF16 values to FP32 without losing information.
        reference = reference.float()
    assert value.dtype == reference.dtype and value.shape == reference.shape, (case, stage, value.shape, value.dtype)
    assert torch.equal(value.view(torch.uint8), reference.view(torch.uint8)), (case, stage)


def check_split(variant, checkpoint, examples, destination):
    import torch
    from funasr.auto.auto_model_vllm import AutoModelVLLM

    engine = AutoModelVLLM(model=str(checkpoint), jev_precision="reference", max_model_len=2048,
                           max_num_seqs=2, gpu_memory_utilization=0.30 if variant == "tiny" else 0.88)
    front = engine._engine.frontend
    for batch in (1, 2):
        cases = iter(CASES[variant])
        total_markers = 0
        def check_finish(item, hidden):
            nonlocal total_markers
            case = next(cases)
            meta = json.loads((destination / (case + ".json")).read_bytes())
            ref = torch.load(destination / (case + ".pt"), map_location="cpu", weights_only=True)
            assert item.input_ids == meta["ids"] and item.positions == meta["positions"], case
            total_markers += len(item.positions)
            require_same_bits(case, "prompt", item.prompt_embeds, ref["prompt"])
            require_same_bits(case, "hidden", hidden, ref["hidden"])
            got = {}
            def collect(name):
                def save(_m, _args, out):
                    assert name not in got
                    got[name] = out.squeeze(-1) if name == "noul" else out
                return save
            hooks = [getattr(front.decision_heads, name).register_forward_hook(collect(name)) for name in HEADS]
            try:
                decision = finish(item, hidden)
            finally:
                for h in hooks:
                    h.remove()
            for name in HEADS:
                require_same_bits(case, name, got[name], ref[name])
            return decision

        finish = front.finish
        llm = engine._engine.vllm_engine
        with patch.object(front, "finish", side_effect=check_finish), patch.object(llm, "encode", wraps=llm.encode) as encode:
            rows = engine.generate(requests_for(variant, examples), key=list(CASES[variant]),
                                   jev_base_dir=examples, batch_size=batch)
        assert next(cases, None) is None
        assert total_markers == (123 if variant == "tiny" else 3)
        assert [len(call.args[0]) for call in encode.call_args_list] == [
            len(CASES[variant][i:i+batch]) for i in range(0, len(CASES[variant]), batch)]
        expected = [{"key": c, "decision": json.loads((destination / (c+".json")).read_bytes())["decision"]}
                    for c in CASES[variant]]
        assert json.dumps(rows, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)


class JevPrecisionTests(unittest.TestCase):
    def test_tiny_audio_norm_keeps_parameter_and_rounds_before_weight(self):
        import torch
        from torch import nn
        from types import SimpleNamespace
        from funasr.models.qwen_audio_jev.vllm_audio_norm import install_jev_audio_norm

        def norm():
            m = nn.Identity()
            m.weight = nn.Parameter(torch.linspace(.8, 1.2, 128, dtype=torch.bfloat16))
            m.variance_epsilon = 1e-6
            return m
        q, k = norm(), norm()
        scoped = SimpleNamespace(self_attn=SimpleNamespace(q_norm=q, k_norm=k), input_layernorm=nn.Identity())
        before = q.weight
        install_jev_audio_norm(SimpleNamespace(layers=[scoped]))
        self.assertIs(q.weight, before)
        # A small integer pattern has an exact FP32 sum of squares independent of reduction order.
        x = (torch.arange(128) % 7 - 3).to(torch.bfloat16).reshape(1,1,1,128)
        average = sum(int(i)**2 for i in x.reshape(-1)) / 128
        y = x.float() * torch.rsqrt(torch.tensor(average + q.variance_epsilon))
        expected = y.bfloat16() * q.weight
        self.assertFalse(torch.equal(expected, (y*q.weight.float()).bfloat16()))
        for module in (q,k):
            require_same_bits("audio", "norm", module(x), expected)
        self.assertIs(scoped.input_layernorm(x), x)

        # This row places an output on a BF16 rounding boundary. The FP32
        # four-lane accumulation followed by the warp sum gives the variance below.
        index = torch.arange(128)
        row = (((2 * index + 2835) % 179 - 89) / (1 + (19 * index + 2835) % 17)).bfloat16()
        rows = row.repeat(16, 1)
        legacy_variance = torch.tensor(328.26654052734375)
        expected = (rows.float() * torch.rsqrt(legacy_variance + q.variance_epsilon)).bfloat16()
        require_same_bits("audio", "128-channel reduction", q(rows), expected * q.weight)

    def compare_checkout(self, variant):
        if os.getenv("JEV_TEST_PARITY") != "1":
            self.skipTest("set JEV_TEST_PARITY=1 for the paired GPU environments")
        checkpoint = os.getenv("JEV_TEST_" + variant.upper() + "_CHECKPOINT")
        if not checkpoint:
            self.skipTest(f"no local {variant} checkpoint configured")
        examples = Path(os.environ["JEV_TEST_EXAMPLES"]).resolve(strict=True)
        reference_python = os.path.abspath(os.environ["JEV_TEST_HF_PYTHON"])
        env = os.environ.copy()
        env.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(__file__).resolve())
            command = [variant, str(Path(checkpoint).resolve(strict=True)), str(examples), tmp]
            ref_env = env.copy()
            for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "LD_LIBRARY_PATH"):
                ref_env.pop(key, None)
            if os.getenv("JEV_TEST_HF_LIBRARY_PATH"):
                ref_env["LD_LIBRARY_PATH"] = os.environ["JEV_TEST_HF_LIBRARY_PATH"]
            ref_env["PATH"] = str(Path(reference_python).parent) + os.pathsep + env["PATH"]
            subprocess.run([reference_python, "-I", path, "reference", *command], env=ref_env, check=True)
            subprocess.run([sys.executable, path, "split", *command], env=env, check=True)

    def test_tiny_against_official_hf(self):
        self.compare_checkout("tiny")

    def test_base_against_official_hf(self):
        self.compare_checkout("base")


if __name__ == "__main__":
    mode, variant, checkpoint, examples, destination = sys.argv[1:]
    runner = {"reference": capture_reference, "split": check_split}[mode]
    runner(variant, Path(checkpoint), Path(examples), Path(destination))
