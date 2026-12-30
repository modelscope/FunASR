from types import SimpleNamespace

import pytest

from funasr.cli import MODEL_CONFIGS
from funasr.download import download_model_from_hub
from funasr.download.name_maps_from_hub import name_maps_hf


def test_hf_paraformer_en_alias_targets_english_checkpoint():
    assert name_maps_hf["paraformer-en"] == "funasr/paraformer-en"


def test_hf_cli_sensevoice_default_downloads_huggingface_repo(monkeypatch, tmp_path):
    requested = []

    def fake_download(model, *args, **kwargs):
        requested.append(model)
        return str(tmp_path)

    monkeypatch.setattr(download_model_from_hub, "get_or_download_model_dir_hf", fake_download)

    download_model_from_hub.download_model(model=MODEL_CONFIGS["sensevoice"]["model"], hub="hf")

    assert requested == ["FunAudioLLM/SenseVoiceSmall"]


@pytest.mark.parametrize(
    ("hub", "vad", "speaker", "expected_hubs"),
    [
        ("ms", "fsmn-vad", "cam++", ("ms", "ms")),
        ("hf", "fsmn-vad", "cam++", ("hf", "hf")),
        ("hf", "/local/vad", "iic/speech_eres2netv2_sv_zh-cn_16k-common", ("ms", "ms")),
    ],
)
def test_standalone_component_hubs(monkeypatch, hub, vad, speaker, expected_hubs):
    from test_fun_asr_nano_openai_response import load_service_module

    module = load_service_module(monkeypatch)
    calls = []
    engine_calls = []
    monkeypatch.setattr(
        module, "AutoModel", lambda **kwargs: calls.append(kwargs) or object()
    )
    module.FunASRNanoVLLM = SimpleNamespace(
        from_pretrained=lambda **kwargs: engine_calls.append(kwargs) or object()
    )
    module.load_engine(SimpleNamespace(
        model="FunAudioLLM/Fun-ASR-Nano-2512", hub=hub, device="cpu",
        dtype="fp32", max_model_len=2048, gpu_memory_utilization=0.5,
        vad_model=vad, spk_model=speaker,
    ))

    assert engine_calls[0]["hub"] == hub
    assert [(call["model"], call.get("hub", "ms")) for call in calls] == list(
        zip((vad, speaker), expected_hubs)
    )


@pytest.mark.parametrize(
    ("hub", "vad", "speaker", "vad_kwargs", "spk_kwargs", "expected"),
    [
        ("ms", "fsmn-vad", "cam++", {}, {}, [("fsmn-vad", "ms"), ("cam++", "ms")]),
        ("hf", "fsmn-vad", "cam++", {}, {}, [("fsmn-vad", "hf"), ("cam++", "hf")]),
        ("hf", "fsmn-vad", "/local/speaker", {"hub": "ms"}, {"hub": "hf"},
         [("fsmn-vad", "ms"), ("/local/speaker", "hf")]),
        ("hf", None, None, {}, {}, []),
    ],
)
def test_nano_pipeline_component_hubs(
    monkeypatch, hub, vad, speaker, vad_kwargs, spk_kwargs, expected
):
    import sys
    import funasr
    from funasr.models.fun_asr_nano.inference_vllm_pipeline import FunASRNanoVLLMPipeline

    calls = []
    engine_calls = []
    monkeypatch.setattr(
        funasr, "AutoModel",
        lambda model, **kwargs: calls.append((model, kwargs.get("hub", "ms"))) or object(),
    )
    monkeypatch.setitem(sys.modules, "funasr.models.fun_asr_nano.inference_vllm",
        SimpleNamespace(FunASRNanoVLLM=SimpleNamespace(
            from_pretrained=lambda **kwargs: engine_calls.append(kwargs)
            or SimpleNamespace(device=kwargs["device"])
        ))
    )
    monkeypatch.setitem(sys.modules, "funasr.models.campplus.cluster_backend",
        SimpleNamespace(ClusterBackend=lambda **kwargs: SimpleNamespace(to=lambda device: object()))
    )
    original_vad_kwargs = vad_kwargs.copy()
    original_spk_kwargs = spk_kwargs.copy()
    pipeline = FunASRNanoVLLMPipeline(
        hub=hub, device="cpu", vad_model=vad, spk_model=speaker,
        vad_kwargs=vad_kwargs, spk_kwargs=spk_kwargs,
    )

    assert engine_calls[0]["hub"] == hub
    assert calls == expected
    assert (pipeline.vad_model is None) == (vad is None)
    assert (pipeline.spk_model is None) == (speaker is None)
    assert vad_kwargs == original_vad_kwargs
    assert spk_kwargs == original_spk_kwargs
