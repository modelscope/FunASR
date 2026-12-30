from importlib import import_module
import json
import sys
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import pytest

from funasr.download.download_model_from_hub import download_model


FLAG = "FUNASR_MODELSCOPE_LOCAL_ONLY"
VAD = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    module = import_module("modelscope.hub.snapshot_download")

    monkeypatch.setenv(FLAG, "1")
    path = tmp_path / "snapshot"
    path.mkdir()
    (path / "config.yaml").write_text("model: Demo\n", encoding="utf-8")
    (path / "model.pt").touch()
    download = Mock(return_value=str(path))
    monkeypatch.setattr(module, "snapshot_download", download)
    return download, path


@pytest.mark.parametrize("model,model_id", [("iic/SenseVoiceSmall", "iic/SenseVoiceSmall"), ("fsmn-vad", VAD)])
def test_cached_model_and_alias(snapshot, model, model_id):
    download, path = snapshot
    result = download_model(model=model, model_revision="v1", hub="modelscope")
    download.assert_called_once_with(
        model_id, revision="v1", user_agent=ANY, local_files_only=True
    )
    assert result["model"] == "Demo"
    assert result["init_param"] == str(path / "model.pt")


@pytest.mark.parametrize("value", [None, "0"])
def test_default_lookup_stays_online(snapshot, monkeypatch, value):
    download, _ = snapshot
    if value is None:
        monkeypatch.delenv(FLAG)
    else:
        monkeypatch.setenv(FLAG, value)
    download_model(model="fsmn-vad", check_latest=False)
    assert download.call_args.args == (VAD,)
    assert download.call_args.kwargs["revision"] == "master"
    assert "local_files_only" not in download.call_args.kwargs


def test_cache_miss_names_the_resolved_model_and_revision(snapshot):
    download, _ = snapshot
    download.side_effect = OSError("missing snapshot")
    with pytest.raises(RuntimeError) as error:
        download_model(model="fsmn-vad", model_revision="release-1")
    assert VAD in str(error.value) and "release-1" in str(error.value)
    assert error.value.__cause__ is download.side_effect
    assert download.call_count == 1


@pytest.mark.parametrize("filename", ["config.yaml", "model.pt"])
def test_incomplete_cached_snapshot(snapshot, filename):
    _, path = snapshot
    metadata = {"file_path_metas": {"config": "config.yaml", "init_param": "model.pt"}}
    (path / "configuration.json").write_text(json.dumps(metadata), encoding="utf-8")
    (path / filename).unlink()
    with pytest.raises(FileNotFoundError, match=filename):
        download_model(model="fsmn-vad")


def test_cached_files_without_a_config(snapshot):
    _, path = snapshot
    (path / "config.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="owner/name.*revision v1") as error:
        download_model(model="owner/name", model_revision="v1")
    assert str(path) in str(error.value)


def test_local_paths_and_registered_names(snapshot):
    download, path = snapshot
    assert download_model(model=str(path))["model"] == "Demo"
    assert download_model(model="owner/name", model_path=str(path))["model"] == "Demo"
    download.assert_not_called()
    download.side_effect = OSError("no snapshot for a registered class")
    assert download_model(model="MyRegisteredModel")["model"] == "MyRegisteredModel"


def test_hf_lookup_is_independent(snapshot, monkeypatch):
    ms_download, path = snapshot
    hf_download = Mock(return_value=str(path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=hf_download))
    assert download_model(model="owner/name", hub="hf")["model"] == "Demo"
    ms_download.assert_not_called()
    hf_download.assert_called_once_with("owner/name")


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("hub", ["ms", "modelscope"])
@pytest.mark.parametrize("flag", ["1", "0", None])
def test_nano_vllm_respects_modelscope_local_only(snapshot, monkeypatch, hub, flag, streaming):
    from funasr.models.fun_asr_nano.inference_vllm import FunASRNanoVLLM
    from funasr.models.fun_asr_nano.inference_vllm_streaming import FunASRNanoStreamingVLLM

    download, path = snapshot
    if flag is None:
        monkeypatch.delenv(FLAG)
    else:
        monkeypatch.setenv(FLAG, flag)

    # Exercise snapshot resolution without constructing a vLLM engine.
    engine = Mock()
    loader = FunASRNanoStreamingVLLM if streaming else FunASRNanoVLLM
    load = loader.from_pretrained.__func__
    load(engine, model="owner/nano", hub=hub, revision="v1")

    expected = {"local_files_only": True} if flag == "1" else {}
    download.assert_called_once_with("owner/nano", revision="v1", **expected)
    assert engine.call_args.kwargs["model_dir"] == str(path)
    assert "revision" not in engine.call_args.kwargs
    assert "local_files_only" not in engine.call_args.kwargs
