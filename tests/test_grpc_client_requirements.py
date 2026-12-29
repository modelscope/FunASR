from pathlib import Path

from packaging.requirements import Requirement


def test_grpc_client_declares_wav_reader():
    requirements = Path(__file__).resolve().parents[1] / "runtime/python/grpc/requirements.txt"
    packages = {
        Requirement(line).name.lower()
        for line in requirements.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert "soundfile" in packages
