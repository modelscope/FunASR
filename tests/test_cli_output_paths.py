import os
from pathlib import Path
import subprocess
import sys

import pytest


CLI = Path(__file__).resolve().parents[1] / "funasr" / "cli.py"

# Run the real CLI entry point and writer, replacing only the inference dependencies.
RUN_CLI = """
import runpy
import sys
import types

module = types.ModuleType("funasr")
module.__version__ = "test"

class FakeModel:
    def __init__(self, **kwargs):
        pass

    def generate(self, **kwargs):
        return [{"text": "fixture transcript"}]

module.AutoModel = FakeModel
sys.modules["funasr"] = module
sys.modules["torch"] = types.ModuleType("torch")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.parametrize(
    "collision", ["same-file", "hard-link-to-other-input", "hard-link-via-new-parent", "none"]
)
def test_cli_output_does_not_overwrite_input(tmp_path, collision):
    audio = tmp_path / "clip.txt" if collision == "same-file" else tmp_path / "clip.wav"
    audio.write_bytes(b"fixture media")
    out = tmp_path if collision == "same-file" else tmp_path / "out"
    out.mkdir(exist_ok=True)
    inputs = [audio]
    target = out / "clip.txt"
    if collision.startswith("hard-link"):
        other = tmp_path / "later.wav"
        other.write_bytes(b"later input")
        inputs.append(other)
        try:
            os.link(other, target)
        except OSError as exc:
            pytest.skip(f"Cannot create a hard link: {exc}")

        if collision == "hard-link-via-new-parent":
            out = out / "new" / ".."

    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", RUN_CLI, str(CLI),
         *map(str, inputs), "--device", "cpu", "-o", str(out)],
        capture_output=True,
        text=True,
    )

    if collision == "none":
        assert result.returncode == 0, result.stderr
        assert target.read_text(encoding="utf-8").strip() == "fixture transcript"
    else:
        assert result.returncode == 2, result.stdout + result.stderr
        assert "would overwrite input media" in result.stderr
        if collision.startswith("hard-link"):
            assert other.read_bytes() == b"later input"
            assert not (target.parent / "later.txt").exists()
    assert audio.read_bytes() == b"fixture media"


def test_cli_rejects_output_directory_blocked_by_file(tmp_path):
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"fixture media")
    blocked = tmp_path / "blocked"
    blocked.write_bytes(b"existing file")

    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", RUN_CLI, str(CLI),
         str(audio), "--device", "cpu", "-o", str(blocked / "out")],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "Cannot create output directory" in result.stderr
    assert blocked.read_bytes() == b"existing file"
