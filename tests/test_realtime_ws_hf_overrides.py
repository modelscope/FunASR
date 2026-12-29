import sys
import types

import pytest

from test_realtime_ws_service import load_service_module


@pytest.mark.parametrize("value", ["[]", "[1]", '"model"', "1", "true", "false", "null"])
def test_cli_rejects_non_object_hf_overrides(value, capsys):
    parser = load_service_module().build_arg_parser()

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--hf-overrides", value])

    assert exc.value.code == 2
    assert "JSON object" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["{", "{bad}", '{"architectures":}'])
def test_cli_rejects_malformed_hf_overrides(value):
    parser = load_service_module().build_arg_parser()

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--hf-overrides", value])

    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("{}", {}),
        ('{"architectures":["Qwen2ForCausalLM"]}', {"architectures": ["Qwen2ForCausalLM"]}),
        ('{"rope_scaling":{"factor":2.0},"use_cache":false}',
         {"rope_scaling": {"factor": 2.0}, "use_cache": False}),
    ],
)
def test_cli_preserves_hf_override_objects(value, expected):
    parser = load_service_module().build_arg_parser()

    args = parser.parse_args(["--hf-overrides", value])

    assert args.hf_overrides == expected

@pytest.mark.parametrize(
    ("hub", "speaker", "endpoint", "expected"),
    [
        ("ms", "cam++", "server", [("fsmn-vad", "ms"), ("cam++", "ms")]),
        ("hf", "cam++", "server", [("fsmn-vad", "hf"), ("cam++", "hf")]),
        ("hf", "iic/speech_eres2netv2_sv_zh-cn_16k-common", "client",
         [("iic/speech_eres2netv2_sv_zh-cn_16k-common", "ms")]),
    ],
)
def test_realtime_component_hubs(monkeypatch, hub, speaker, endpoint, expected):
    import funasr

    module = load_service_module()
    calls = []
    engine_calls = []
    monkeypatch.setattr(
        funasr, "AutoModel",
        lambda model, **kwargs: calls.append((model, kwargs.get("hub", "ms"))) or object(),
    )
    vllm_stub = types.ModuleType("funasr.auto.auto_model_vllm")
    vllm_stub.AutoModelVLLM = lambda **kwargs: engine_calls.append(kwargs) or object()
    monkeypatch.setitem(sys.modules, vllm_stub.__name__, vllm_stub)
    monkeypatch.setattr(module, "RealtimeBatchingEngine", lambda engine, **kwargs: engine)
    args = module.build_arg_parser().parse_args([
        "--hub", hub, "--enable-spk", "--spk-model", speaker,
        "--endpoint-mode", endpoint,
    ])

    first = module.load_models(args)
    second = module.load_models(args)

    assert first == second
    assert len(engine_calls) == 1
    assert engine_calls[0]["hub"] == hub
    assert calls == expected
    assert (first[2] is None) == (endpoint == "client")
