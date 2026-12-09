import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from funasr.auto.auto_model_vllm import AutoModelVLLM, check_vllm_applicable
from funasr.models.qwen_audio_jev.inference_vllm import JevVLLMEngine


@pytest.mark.parametrize("options", [{}, {"enforce_eager": False}])
def test_vllm_factory_dispatches_jev_text_pooling(tmp_path, options):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen_audio_jev"}))
    with patch("funasr.models.qwen_audio_jev.inference_vllm.JevVLLMEngine") as engine:
        model = AutoModelVLLM(model=str(tmp_path), max_model_len=1024,
                              gpu_memory_utilization=0.7, **options)
        assert model.model_type == "Qwen-Audio-Jev"
        assert check_vllm_applicable(model.model_type)
        assert "pooling" in model.supported_models()[model.model_type]["reason"]
        engine.assert_called_once_with(
            model_dir=str(tmp_path), device="cuda:0", dtype="bf16", tensor_parallel_size=1,
            gpu_memory_utilization=0.7, max_model_len=1024, enforce_eager=True,
        )
        requests = [{"audio": "sample.wav", "task": "noul", "question": "Speech?"}]
        assert model.generate(requests) is engine.return_value.generate.return_value
        engine.return_value.generate.assert_called_once_with(requests)


@pytest.mark.parametrize(("name", "factory"), [
    ("FunASRNano", "funasr.models.fun_asr_nano.inference_vllm.FunASRNanoVLLM"),
    ("GLMASR", "funasr.models.glm_asr.inference_vllm.GLMASRVLLMEngine"),
    ("LLMASR", "funasr.models.fun_asr_nano.inference_vllm.FunASRNanoVLLM"),
])
def test_yaml_asr_model_keeps_its_engine(tmp_path, name, factory):
    (tmp_path / "config.yaml").write_text("model: " + name)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen_audio_jev"}))
    with patch(factory) as engine:
        model = AutoModelVLLM(model=str(tmp_path))
        assert model._engine is engine.return_value
        assert model.model_type == name
        if name != "GLMASR":
            assert engine.call_args.kwargs["enforce_eager"] is False


def test_an_unrelated_hf_checkpoint_is_not_treated_as_jev(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    with pytest.raises(ValueError, match="config.yaml"):
        AutoModelVLLM(model=str(tmp_path))


def test_jev_hf_revision_is_resolved_before_dispatch(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "qwen_audio_jev", "architectures": ["JevForAudioDecision"],
    }))
    with patch("huggingface_hub.snapshot_download", return_value=str(tmp_path)) as fetch, (
        patch("funasr.models.qwen_audio_jev.inference_vllm.JevVLLMEngine")
    ) as engine:
        AutoModelVLLM(model="org/jev", hub="hf", revision="chosen-revision", max_num_seqs=2)
    fetch.assert_called_once_with("org/jev", revision="chosen-revision")
    assert engine.call_args.kwargs["model_dir"] == str(tmp_path)
    assert engine.call_args.kwargs["max_num_seqs"] == 2
    assert "revision" not in engine.call_args.kwargs


@pytest.mark.parametrize("has_yaml", [True, False])
def test_jev_type_with_unexpected_architecture_is_rejected(tmp_path, has_yaml):
    if has_yaml:
        (tmp_path / "config.yaml").write_text("model: Qwen-Audio-Jev")
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "qwen_audio_jev", "architectures": ["SomeOtherModel"],
    }))
    with pytest.raises(ValueError, match="JevForAudioDecision"):
        AutoModelVLLM(model=str(tmp_path))


@pytest.mark.parametrize("options", [{"dtype": "fp16"}, {"tensor_parallel_size": 2}])
def test_unsupported_precision_or_sharding_fails_before_loading(options):
    with pytest.raises(ValueError):
        JevVLLMEngine("unused", **options)


@pytest.mark.parametrize(("options", "backend"), [({}, "triton"), ({"max_num_batched_tokens": None, "enable_prefix_caching": None}, "triton"), ({"jev_precision": "native", "gdn_prefill_backend": "flashinfer"}, "flashinfer")])
def test_split_engine_initializes_one_text_only_pooling_model(tmp_path, options, backend):
    llm = Mock()
    frontend = Mock()
    backbone = tmp_path / "backbone"
    prepare = Mock(return_value=backbone)
    register = Mock()
    modules = {
        "vllm": SimpleNamespace(LLM=llm, PoolingParams=SimpleNamespace),
        "vllm.config": SimpleNamespace(PoolerConfig=SimpleNamespace),
        "funasr.models.qwen_audio_jev.split_jev": SimpleNamespace(
            JevSplitFrontend=frontend, prepare_jev_backbone=prepare,
        ),
        "funasr.models.qwen_audio_jev.vllm_text": SimpleNamespace(register_jev_vllm_text=register),
    }
    with patch.dict(sys.modules, modules), patch("torch.cuda.device_count", return_value=1):
        engine = JevVLLMEngine(str(tmp_path), backbone_cache_dir=backbone.parent,
                               max_model_len=1024, **options)
    register.assert_called_once_with()
    prepare.assert_called_once_with(str(tmp_path), cache_dir=backbone.parent)
    frontend.assert_called_once_with(str(tmp_path), device="cuda:0", dtype=torch.bfloat16, seq_length=1024)
    if options.get("jev_precision") == "native":
        assert "hf_overrides" not in llm.call_args.kwargs
    else:
        assert llm.call_args.kwargs["hf_overrides"]["architectures"] == ["JevReferenceTextForPooling"]
        assert not llm.call_args.kwargs["enable_chunked_prefill"]
        assert llm.call_args.kwargs["max_num_batched_tokens"] == 1024
    options = llm.call_args.kwargs
    assert options["model"] == str(backbone) and options["runner"] == "pooling"
    assert options["gdn_prefill_backend"] == backend
    assert options["enable_prompt_embeds"] and options["pooler_config"].tok_pooling_type == "ALL"
    assert options["pooler_config"].task == "token_embed"
    assert not options["pooler_config"].use_activation and not engine.pooling_params.use_activation


@pytest.mark.parametrize("options", [
    {"jev_precision": "unknown"}, {"max_num_batched_tokens": 16},
    {"enable_prefix_caching": True}, {"enable_chunked_prefill": True},
])
def test_reference_precision_rejects_incompatible_scheduling(options):
    with patch("torch.cuda.device_count", return_value=1), pytest.raises(ValueError):
        JevVLLMEngine("unused", max_model_len=1024, **options)


@pytest.mark.parametrize("batch_size", [None, 2, 100])
def test_split_engine_batches_embeddings_and_gathers_marker_positions(tmp_path, batch_size):
    from threading import Lock

    engine = JevVLLMEngine.__new__(JevVLLMEngine)
    engine._lock = Lock()
    engine.max_num_seqs = 2
    engine.pooling_params = object()
    engine.vllm_engine = Mock()
    engine.frontend = Mock()
    requests = [{"question_id": name} for name in ("one", "stream", "last")]
    tensors = [torch.arange(n * 4).reshape(n, 4).bfloat16() for n in (3, 5, 2)]
    positions = [[2], [1, 3], [1]]
    engine.frontend.prepare.side_effect = [
        SimpleNamespace(prompt_embeds=x, positions=p) for x, p in zip(tensors, positions)
    ]
    engine.frontend.finish.side_effect = lambda _, hidden: {"rows": hidden.tolist()}

    def encode(prompts, *, pooling_params, pooling_task, use_tqdm):
        assert pooling_task == "token_embed"
        assert pooling_params is engine.pooling_params
        assert not use_tqdm
        assert all(set(p) == {"prompt_embeds"} for p in prompts)
        return [
            SimpleNamespace(outputs=SimpleNamespace(data=prompt["prompt_embeds"] + 10),
                            prompt_token_ids=[0] * len(prompt["prompt_embeds"]))
            for prompt in prompts
        ]

    engine.vllm_engine.encode.side_effect = encode
    rows = engine.generate(requests, key=["A", "B", "C"], batch_size=batch_size, jev_base_dir=tmp_path)
    assert [len(call.args[0]) for call in engine.vllm_engine.encode.call_args_list] == [2, 1]
    assert [call.args[0] for call in engine.frontend.prepare.call_args_list] == requests
    assert all(call.kwargs["base_dir"] == tmp_path for call in engine.frontend.prepare.call_args_list)
    assert rows == [{"key": k, "decision": {"rows": (x + 10)[p].tolist()}}
                    for k, x, p in zip(("A", "B", "C"), tensors, positions)]
    with pytest.raises(ValueError, match="dictionary"):
        engine.generate("sample.wav")
    with pytest.raises(ValueError, match="key"):
        engine.generate(requests, key=["A"])


@pytest.mark.skipif(not (os.getenv("JEV_TEST_CHECKPOINT") and os.getenv("JEV_TEST_AUDIO")
                         and os.getenv("JEV_TEST_BACKEND") == "vllm-factory"),
                    reason="requires a local Jev checkout, one BF16 CUDA GPU and sample audio")
def test_real_local_jev_vllm_factory():
    engine = AutoModelVLLM(model=os.environ["JEV_TEST_CHECKPOINT"], max_model_len=2048,
                           gpu_memory_utilization=0.8, enforce_eager=True)
    path = str(Path(os.environ["JEV_TEST_AUDIO"]).resolve(strict=True))
    requests = [
        {"audio": path, "task": "noul", "question": "Is there speech?"},
        {"audio": path, "task": "choice", "question": "What do you hear?", "criteria": ["speech", "music"]},
    ]
    rows = engine.generate(requests, key=["noul", "choice"])
    assert [r["key"] for r in rows] == ["noul", "choice"]
    assert 0 <= rows[0]["decision"]["answers"]["q1"]["noul"] <= 1
    assert rows[1]["decision"]["answers"]["q1"]["choice"] in requests[1]["criteria"]


def test_live_session_reuses_independent_audio_positions_and_retries(monkeypatch):
    from threading import Lock
    stream = pytest.importorskip("qwen_audio_jev.hf.streaming_jev")

    engine = JevVLLMEngine.__new__(JevVLLMEngine)
    engine.jev_precision = "native"
    engine._lock = Lock()
    engine.vllm_engine = Mock()
    engine.vllm_engine.llm_engine.vllm_config.cache_config.enable_prefix_caching = False
    engine.pooling_params = object()
    engine.frontend = SimpleNamespace(
        config=SimpleNamespace(hidden_size=2, variant="tiny"),
        processor=SimpleNamespace(max_length=12),
        dtype=torch.float32, device=torch.device("cpu"),
        embedding=torch.nn.Embedding.from_pretrained(torch.tensor([[0., 0.], [1., 0.], [0., 1.]])),
        decision_heads=SimpleNamespace(noul=torch.nn.Linear(2, 1, bias=False)),
    )
    monkeypatch.setattr(stream, "stream_prefix", lambda *args, **kwargs: ([1], 2))
    monkeypatch.setattr(stream, "chunk_features", lambda proc, packet: [packet[:2].view(1, 2)])
    engine.frontend.encode_audio = Mock(side_effect=lambda speech: [speech[0]])
    prompts = []

    def encode(data, **options):
        prompt = data[0]["prompt_embeds"].clone()
        prompts.append(prompt)
        assert options["pooling_task"] == "token_embed"
        return [SimpleNamespace(outputs=SimpleNamespace(data=prompt.cumsum(0)))]

    engine.vllm_engine.encode.side_effect = encode
    model = AutoModelVLLM.__new__(AutoModelVLLM)
    model.model_type, model._engine = "Qwen-Audio-Jev", engine
    first = model.streaming_session(task="noul", question="Speech?")
    second = model.streaming_session(task="noul", question="Speech?")
    assert first.push(torch.ones(1000)) == []
    assert len(first.push(torch.ones(4120))) == 2
    assert len(second.push(torch.zeros(2560))) == 1
    assert [p.shape[0] for p in prompts] == [3, 5, 3]
    assert torch.equal(prompts[0], prompts[1][:3])
    assert not torch.equal(prompts[0], prompts[2])
    assert all(len(args[0]) == 1 for args, _ in engine.frontend.encode_audio.call_args_list)
    engine.vllm_engine.encode.side_effect = RuntimeError("injected")
    with pytest.raises(RuntimeError, match="injected"):
        first.push(torch.ones(3000))
    engine.vllm_engine.encode.side_effect = encode
    step, = first.push(torch.ones(3000))
    assert step["step"] == 3
    with pytest.raises(ValueError, match="Partial"):
        first.finish()
    tail, = first.finish(pad_final_chunk=True)
    assert tail["step"] == 4 and tail["end_sample"] == 8120
    with pytest.raises(ValueError, match="closed"):
        first.push([])
    assert second.finish() == []
    engine.jev_precision = "reference"
    with pytest.raises(ValueError, match="native"):
        model.streaming_session(task="noul", question="Speech?")
