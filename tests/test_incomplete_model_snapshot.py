"""Check local and downloaded snapshots without model weights or hub access."""

import json

import pytest

from funasr.download import download_model_from_hub as loader


@pytest.fixture(params=["ms", "hf"])
def snapshot(request, tmp_path, monkeypatch):
    monkeypatch.delenv("FUNASR_MODELSCOPE_LOCAL_ONLY", raising=False)
    metas = {"config": "config.yaml", "init_param": "checkpoints/weights.pt"}
    (tmp_path / "configuration.json").write_text(json.dumps({"file_path_metas": metas}))
    (tmp_path / "config.yaml").write_text("model: Demo\nmodel_conf: {}\ninit_param: null\n")

    def load(*, model=None, **kwargs):
        return loader.download_model(model=model or str(tmp_path), hub=request.param, **kwargs)

    return load


def test_incomplete_local_snapshot(snapshot, tmp_path):
    with pytest.raises(FileNotFoundError, match="weights.pt"):
        snapshot()
    with pytest.raises(FileNotFoundError, match="weights.pt"):
        snapshot(model="owner/model", model_path=str(tmp_path))


def test_incomplete_download(snapshot, tmp_path, monkeypatch):
    def cached(*args, **kwargs):
        return str(tmp_path)

    monkeypatch.setattr(loader, "get_or_download_model_dir", cached)
    monkeypatch.setattr(loader, "get_or_download_model_dir_hf", cached)
    with pytest.raises(FileNotFoundError, match="weights.pt"):
        snapshot(model="owner/model")


def test_checkpoint_resolution(snapshot, tmp_path):
    alternate = tmp_path / "alternate.pt"
    alternate.touch()
    assert snapshot(init_param=str(alternate))["init_param"] == str(alternate)
    assert snapshot(is_training=True)["model"] == "Demo"
    assert snapshot(init_param=None)["init_param"] is None
    with pytest.raises(FileNotFoundError, match="alternate-missing.pt"):
        snapshot(init_param=str(tmp_path / "alternate-missing.pt"))

    weights = tmp_path / "checkpoints" / "weights.pt"
    weights.parent.mkdir()
    weights.touch()
    assert snapshot()["init_param"] == str(weights)


def test_config_without_declared_weights(snapshot, tmp_path):
    (tmp_path / "configuration.json").write_text(
        json.dumps(
            {"file_path_metas": {"config": "config.yaml", "optional": {"init_param": "other.pt"}}}
        )
    )
    assert snapshot()["model"] == "Demo"


def test_checkpoint_from_yaml(snapshot, tmp_path):
    weights = tmp_path / "alternative.pt"
    weights.touch()
    (tmp_path / "config.yaml").write_text(f"model: Demo\ninit_param: {weights.as_posix()}\n")
    assert snapshot()["init_param"] == weights.as_posix()


def test_empty_override_does_not_skip_existing_weights(snapshot, tmp_path):
    weights = tmp_path / "checkpoints" / "weights.pt"
    weights.parent.mkdir()
    weights.touch()
    with pytest.raises(ValueError, match="Empty init_param"):
        snapshot(init_param="")
    assert snapshot(is_training=True, init_param="")["init_param"] == ""
    assert snapshot(is_training=True, init_param=None)["init_param"] is None
