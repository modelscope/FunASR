import multiprocessing
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf


CLIENT = Path(__file__).resolve().parents[1] / "runtime/triton_gpu/client"


class SpawnPool(ThreadPoolExecutor):
    def map(self, func, tasks):
        # A spawned worker imports the script without running the CLI entry point.
        worker = runpy.run_path(str(CLIENT / "client.py"), run_name="__mp_main__")
        return super().map(worker[func.__name__], tasks)


@pytest.mark.parametrize("cpu_count", [1, 2, 8])
def test_batch_cer_uses_reference_length(tmp_path, monkeypatch, capsys, cpu_count):
    wav = tmp_path / "sample.wav"
    sf.write(wav, np.zeros(1600), 16000)
    scp = tmp_path / "wav.scp"
    trans = tmp_path / "text"
    scp.write_text(f"utt\t{wav}\n", encoding="utf-8")
    trans.write_text("utt\t한국어\n", encoding="utf-8")

    triton = MagicMock()
    server = triton.grpc.InferenceServerClient.return_value.__enter__.return_value
    server.infer.return_value.as_numpy.return_value = np.array(["한국".encode()])
    monkeypatch.setattr(multiprocessing, "cpu_count", lambda: cpu_count)
    monkeypatch.setattr(multiprocessing, "Pool", lambda processes: SpawnPool(max_workers=processes))
    monkeypatch.setattr(sys, "argv", ["client.py", "--wavscp", str(scp), "--trans", str(trans)])
    monkeypatch.syspath_prepend(str(CLIENT))
    with patch.dict(
        sys.modules,
        {
            "tritonclient": triton,
            "tritonclient.grpc": triton.grpc,
            "tritonclient.utils": triton.utils,
        },
    ):
        sys.modules.pop("utils", None)
        sys.modules.pop("speech_client", None)
        runpy.run_path(str(CLIENT / "client.py"), run_name="__main__")

    triton.grpc.InferenceServerClient.assert_called_once()
    server.infer.assert_called_once()
    assert capsys.readouterr().out.splitlines()[-1] == f"CER is: {1 / 3}"
