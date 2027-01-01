"""Check the installed entry points without a model, network or extra dependencies."""

from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def commands(monkeypatch):
    settings = {}
    monkeypatch.setitem(sys.modules, "setuptools", SimpleNamespace(
        setup=settings.update, find_packages=lambda **kwargs: [],
    ))
    runpy.run_path(str(ROOT / "setup.py"))
    for key in ("FUNASR_STRICT_IMPORT", "FUNASR_IMPORT_DEBUG"):
        monkeypatch.delenv(key, raising=False)
    return dict(item.split(" = ") for item in settings["entry_points"]["console_scripts"])


@pytest.mark.parametrize("command, option, expected", [
    ("funasr", "--version", "funasr " + (ROOT / "funasr/version.txt").read_text().strip()),
    ("funasr", "--help", "--subtitle-segment-mode"),
    ("funasr", "-h", "--also-save"),
    ("funasr-server", "--help", "--device"),
    ("funasr-server", "-h", "--model-path"),
])
def test_info_does_not_initialize_sdk(commands, command, option, expected, tmp_path):
    probe = """
import importlib, sys
sys.path.insert(0, sys.argv[1])
module, name = sys.argv[2].split(":")
sys.argv = sys.argv[3:]
try:
    getattr(importlib.import_module(module), name)()
finally:
    assert "funasr" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-IS", "-c", probe, str(ROOT), commands[command], command, option],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert expected in result.stdout
    assert not result.stderr


@pytest.mark.parametrize("command, args, flag", [
    ("funasr", ["audio.wav"], None),
    ("funasr", ["--", "--help"], None),
    ("funasr", ["--bad-option"], None),
    ("funasr", ["--version"], "FUNASR_STRICT_IMPORT"),
    ("funasr-server", ["--device", "cpu", "--help"], None),
    ("funasr-server", ["--version"], None),
    ("funasr-server", ["-h"], "FUNASR_IMPORT_DEBUG"),
])
def test_other_invocations_reach_original_main(commands, monkeypatch, command, args, flag):
    import importlib

    if flag:
        monkeypatch.setenv(flag, "1")
    target = "funasr.cli" if command == "funasr" else "funasr.bin.server"
    monkeypatch.setitem(sys.modules, target, SimpleNamespace(main=lambda: sys.argv[:]))
    monkeypatch.setattr(sys, "argv", [command, *args])
    module, name = commands[command].split(":")
    assert getattr(importlib.import_module(module), name)() == [command, *args]


@pytest.mark.parametrize("broken_dependency", [False, True])
def test_transcription_reports_only_missing_torch(commands, tmp_path, broken_dependency):
    audio = tmp_path / "sample.wav"
    audio.touch()
    if broken_dependency:
        (tmp_path / "torch.py").write_text("import missing_torch_dependency\n", encoding="utf-8")

    probe = """
import importlib, sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
module, name = sys.argv[3].split(":")
sys.argv = sys.argv[4:]
getattr(importlib.import_module(module), name)()
"""
    result = subprocess.run(
        [sys.executable, "-IS", "-c", probe, str(tmp_path), str(ROOT), commands["funasr"],
         "funasr", str(audio), "--device", "cpu", "-f", "srt"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert not result.stdout
    if broken_dependency:
        assert "missing_torch_dependency" in result.stderr
        assert "requires PyTorch" not in result.stderr
    else:
        assert "Traceback" not in result.stderr
        assert "torch and torchaudio" in result.stderr
        assert "https://pytorch.org/get-started/locally/" in result.stderr
