"""Output handling of the Jev CLI example; model responses here are fixtures."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "examples/qwen_audio_jev/classify_instrument.py"
STUB = '''
import os
from pathlib import Path

class AutoModel:
    def __init__(self, **kwargs):
        Path("constructed").touch()

    def generate(self, input, key, **kwargs):
        case = os.environ["OUTPUT_CASE"]
        if case == "race":
            Path("out/decision.json").write_text("other process")
        if case == "full":
            import resource
            import signal
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (64, 64))
        return [{"key": key, "decision": {"answers": {
            "instrument_family": {"type": "choice", "choice": "bass"}}}}]
'''


@pytest.mark.parametrize("case", ["ok", "checkpoint", "alias", "exists", "dangling", "race", "full"])
def test_cli_output(case, tmp_path):
    if case == "full" and not sys.platform.startswith("linux"):
        pytest.skip("Requires Linux file size limit semantics")
    examples, checkpoint, out = (tmp_path / n for n in ("source/examples", "weights", "out"))
    (examples / "audios").mkdir(parents=True)
    checkpoint.mkdir()
    out.mkdir()
    (examples / "audios/choice.wav").touch()
    fixture = {"task": "choice", "audio": ["audios/choice.wav"], "question_id": "instrument_family",
               "criteria": ["bass", "guitar"]}
    (examples / "choice.json").write_text(json.dumps(fixture))
    (tmp_path / "funasr.py").write_text(STUB)
    target = out / "decision.json"
    if case == "checkpoint":
        target = checkpoint / "decision.json"
    elif case == "alias":
        (tmp_path / "alias").symlink_to(checkpoint, target_is_directory=True)
        target = tmp_path / "alias/decision.json"
    elif case == "exists":
        target.write_text("old result")
    elif case == "dangling":
        target.symlink_to(tmp_path / "missing")
    env = dict(os.environ, PYTHONPATH=str(tmp_path), PYTHONDONTWRITEBYTECODE="1", OUTPUT_CASE=case)
    proc = subprocess.run([sys.executable, str(SCRIPT), "--jev-source", str(examples.parent),
                           "--checkpoint", str(checkpoint), "--output", str(target)],
                          env=env, cwd=tmp_path, capture_output=True, text=True, timeout=10)
    if case == "ok":
        assert proc.returncode == 0 and proc.stdout.strip() == "Choice: bass"
        assert json.loads(target.read_bytes())["decision"]["answers"]["instrument_family"]["choice"] == "bass"
    elif case in ("checkpoint", "alias", "exists", "dangling"):
        assert proc.returncode == 2 and not (tmp_path / "constructed").exists()
        if case == "exists":
            assert target.read_text() == "old result"
        elif case == "dangling":
            assert target.is_symlink() and not target.exists()
        else:
            assert not list(checkpoint.iterdir())
    elif case == "race":
        assert proc.returncode != 0 and target.read_text() == "other process"
    else:
        assert proc.returncode != 0 and not target.exists()
    assert all(file == target for file in out.iterdir()), "a temporary output was left behind"
