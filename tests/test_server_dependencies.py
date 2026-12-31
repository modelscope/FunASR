"""Check the packaged HTTP server without downloading a model or binding a port."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]


def test_server_extra_is_optional(monkeypatch):
    metadata = {}
    setuptools = SimpleNamespace(setup=metadata.update, find_packages=lambda **kwargs: [])
    monkeypatch.setitem(sys.modules, "setuptools", setuptools)
    runpy.run_path(str(ROOT / "setup.py"))

    server = {Requirement(dep).name for dep in metadata["extras_require"]["server"]}
    assert {"fastapi", "uvicorn", "python-multipart"} <= server
    assert not server.intersection({"vllm", "torch", "torchaudio"})
    assert not server.intersection(Requirement(dep).name for dep in metadata["install_requires"])


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["funasr-server", "--device", "cpu", *args])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    runpy.run_path(str(ROOT / "funasr/bin/server.py"), run_name="__main__")


@pytest.mark.parametrize("missing", ["uvicorn", "fastapi"])
def test_missing_http_dependency(monkeypatch, capsys, missing):
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace())
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(SystemExit) as error:
        run_cli(monkeypatch)
    assert error.value.code == 1
    message = capsys.readouterr().err
    assert missing in message
    assert 'python -m pip install "funasr[server]"' in message
    assert "vllm" not in message.lower()


def test_help_without_server_extra(monkeypatch, capsys):
    for name in ("uvicorn", "fastapi", "multipart", "python_multipart"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(SystemExit) as result:
        run_cli(monkeypatch, "--help")
    assert result.value.code == 0
    assert "--device" in capsys.readouterr().out


def test_unrelated_import_error_is_preserved(monkeypatch):
    # A broken dependency needs its own traceback.
    import builtins

    original = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "uvicorn":
            raise ModuleNotFoundError("missing h11", name="h11")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    with pytest.raises(ModuleNotFoundError, match="h11"):
        run_cli(monkeypatch)


@pytest.mark.parametrize("missing_multipart", [True, False])
def test_cpu_preload_after_upload_validation(monkeypatch, missing_multipart):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    if missing_multipart:
        for name in ("python_multipart", "multipart"):
            monkeypatch.setitem(sys.modules, name, None)
    else:
        pytest.importorskip("multipart")

    import funasr

    events = []
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(vars(funasr), "AutoModel", lambda **kwargs: events.append("load"))
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: events.append("serve"))
    if missing_multipart:
        with pytest.raises(RuntimeError, match="python-multipart"):
            run_cli(monkeypatch)
        assert events == []
    else:
        run_cli(monkeypatch)
        assert events == ["load", "serve"]
