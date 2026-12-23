import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def download_module(monkeypatch):
    # Load the downloader without importing FunASR's optional model dependencies.
    download_dir = Path(__file__).resolve().parent.parent / "funasr" / "download"
    for name in ("name_maps_from_hub", "download_model_from_hub"):
        module_name = f"funasr.download.{name}"
        spec = importlib.util.spec_from_file_location(module_name, download_dir / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, module_name, module)
        spec.loader.exec_module(module)

    return module


@pytest.fixture
def local_only(download_module, monkeypatch):
    def fail_download(*args, **kwargs):
        pytest.fail("Local model loading must not download from HuggingFace")

    monkeypatch.setattr(download_module, "get_or_download_model_dir_hf", fail_download)


@pytest.mark.parametrize("explicit_model_path", [True, False], ids=["model_path", "local_model"])
def test_download_from_hf_loads_local_config(tmp_path, download_module, local_only, explicit_model_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.yaml").write_text("model: Paraformer\nmodel_conf: {}\n", encoding="utf-8")
    (model_dir / "model.pt").touch()
    kwargs = (
        {"model": "example/asr", "model_path": str(model_dir)}
        if explicit_model_path
        else {"model": str(model_dir)}
    )

    result = download_module.download_model(**kwargs, hub="hf")

    assert result["model"] == "Paraformer"
    assert result["init_param"] == str(model_dir / "model.pt")


@pytest.mark.parametrize("hub", ["hf", "huggingface"])
@pytest.mark.parametrize("revision", [None, "master", "v1", "a" * 40])
def test_hf_snapshot_revision(tmp_path, download_module, monkeypatch, hub, revision):
    snapshot = Mock(return_value=str(tmp_path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    options = {} if revision is None else {"model_revision": revision}
    result = download_module.download_model(model="paraformer-zh", hub=hub, **options)
    assert result["model_path"] == str(tmp_path)
    if revision is None:
        snapshot.assert_called_once_with("funasr/paraformer-zh")
    else:
        snapshot.assert_called_once_with("funasr/paraformer-zh", revision=revision)


def test_hf_invalid_revision_is_not_silently_ignored(download_module, monkeypatch):
    snapshot = Mock(side_effect=ValueError("unknown revision"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    with pytest.raises(ValueError, match="unknown revision"):
        download_module.download_model(model="example/asr", hub="hf", model_revision="missing")
    snapshot.assert_called_once_with("example/asr", revision="missing")
