"""Exercise the first-task guide's install preflight without a network or model."""

from pathlib import Path
import re
import shutil
import subprocess
import sys
import venv

import pytest


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "qwen_audio_jev"


@pytest.mark.parametrize("guide", ["README.md", "README_zh.md"])
def test_cpu_install_uses_one_release_wheel_with_inference_dependencies(guide, tmp_path):
    text = (EXAMPLE / guide).read_text(encoding="utf-8").split('id="jev-source"')[0]
    assert "git clone" not in text
    block, = [s for s in re.findall(r"^```bash\n(.*?)^```", text, re.M | re.S)
              if "qwen_audio_jev-" in s]
    # Record pip arguments without installing packages or calling a hub.
    stub = """python() { printf '%s\\n' "$@"; }
"""
    for count in range(3):
        if count:
            (tmp_path / f"qwen_audio_jev-{count}-py3-none-any.whl").touch()
        run = subprocess.run(["bash", "-c", stub + block], cwd=tmp_path, timeout=10,
                             capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
        if count == 1:
            assert run.returncode == 0, run.stderr
            assert "funasr" in run.stdout.splitlines()
            assert "./qwen_audio_jev-1-py3-none-any.whl[hf]" in run.stdout.splitlines()
        else:
            assert run.returncode != 0
            assert "install" not in run.stdout


@pytest.mark.parametrize("mask", ["3", "GPU-12345678-1234-1234-1234-123456789abc"])
@pytest.mark.parametrize("guide", ["README.md", "README_zh.md"])
def test_setup_preserves_allocated_device(guide, mask, tmp_path):
    blocks = re.findall(r"^```bash\n(.*?)^```", (EXAMPLE / guide).read_text(encoding="utf-8"), re.M | re.S)
    setups = [block for block in blocks if "git clone" in block]
    assert len(setups) == 2  # native and vLLM
    activate = tmp_path / ".venv-jev-vllm/bin/activate"
    activate.parent.mkdir(parents=True)
    activate.touch()
    # Run the shell logic, replacing external tools so no GPU or download is needed.
    stubs = """python3.12() { :; }
git() { :; }
ffmpeg() { :; }
python() { printf '%s\\n' "$CUDA_VISIBLE_DEVICES" >> observed; }
"""
    for block in setups:
        observed = tmp_path / "observed"
        subprocess.run(["bash", "-c", stubs + block], cwd=tmp_path, check=True,
                       env={"PATH": "/usr/bin:/bin", "JEV_DEVICE": "cuda:0",
                            "CUDA_VISIBLE_DEVICES": mask}, timeout=10)
        assert set(observed.read_text().splitlines()) == {mask}
        observed.unlink()


@pytest.mark.parametrize("guide", ["README.md", "README_zh.md"])
def test_unprepared_venv_stops_before_fetching_source(guide, tmp_path):
    blocks = re.findall(r"^```bash\n(.*?)^```", (EXAMPLE / guide).read_text(encoding="utf-8"), re.M | re.S)
    install, = [s for s in blocks if "git clone https://github.com/modelscope/FunASR.git" in s]
    envdir = tmp_path / "empty-venv"
    # A copied macOS interpreter may lose its executable-relative libpython.
    venv.EnvBuilder(with_pip=False, symlinks=sys.platform == "darwin").create(envdir)
    bindir = envdir / "bin"
    git = bindir / "git"
    git.write_text("#!/bin/sh\n: > git-was-called\nexit 91\n", encoding="utf-8")
    git.chmod(0o755)
    shell = shutil.which("bash")
    assert shell is not None
    run = subprocess.run(
        [shell, "-c", install], cwd=tmp_path, capture_output=True, text=True, timeout=15,
        env={"PATH": str(bindir), "HOME": str(tmp_path), "PYTHONNOUSERSITE": "1",
             "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C"},
    )
    assert not (tmp_path / "git-was-called").exists(), "The guide tried to fetch source before checking Python/CUDA"
    assert run.returncode != 0
    if sys.version_info[:2] == (3, 12):
        assert "No module named 'torch'" in run.stderr
    else:
        assert "Python 3.12" in run.stderr


@pytest.mark.parametrize("guide", ["README.md", "README_zh.md", "finetune/README.md", "finetune/README_zh.md"])
def test_install_commands_allow_existing_packages(guide):
    text = (EXAMPLE / guide).read_text(encoding="utf-8").replace("\\\n", " ")
    commands = re.findall(r"python -m pip install [^\n`]+", text)
    assert commands
    for command in commands:
        # A shell variable may preserve an installed accelerator wheel.
        assert not re.search(r"==\s*\d|git\+[^ ]+@[a-f0-9]{40}", command), command
