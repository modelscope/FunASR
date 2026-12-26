"""Exercise the vLLM benchmark's segment handoff without downloading a model."""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf


BENCHMARK = Path(__file__).resolve().parents[1] / "benchmark_vllm.py"


def test_segments_keep_the_source_sample_rate(tmp_path, monkeypatch):
    labels = []
    for index, rate in enumerate((8000, 16000, 24000)):
        sf.write(tmp_path / f"{index:03d}.wav", np.zeros(2 * rate), rate)
        labels.append({"id": index, "ref": "test"})
    manifest = tmp_path / "labels.json"
    manifest.write_text(json.dumps(labels), encoding="utf-8")

    # Two segments from one recording keep the segment and file indices distinct.
    funasr = MagicMock()
    funasr.AutoModel.return_value.generate.side_effect = [
        [{"value": [[0, 1000], [1000, 2000]]}],
        [{"value": [[0, 1000]]}],
        [{"value": [[500, 1500]]}],
    ]
    engine = MagicMock()
    engine.AutoModelVLLM.return_value.generate.side_effect = lambda inputs, **kwargs: [
        {"text": "test"} for _ in inputs
    ]
    argv = [
        str(BENCHMARK),
        "--model", "test",
        "--audio-dir", str(tmp_path),
        "--label-json", str(manifest),
        "--device", "cpu",
        "--skip-pytorch",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    modules = {
        "funasr": funasr,
        "funasr.auto.auto_model_vllm": engine,
        "torch": MagicMock(),
        "kaldialign": MagicMock(),
    }
    # Redirect the segment WAVs into this test's directory.
    write = sf.write
    segments = []

    def save_segment(path, audio, samplerate):
        target = tmp_path / Path(path).name
        write(target, audio, samplerate)
        segments.append(sf.info(target))

    monkeypatch.setattr(sf, "write", save_segment)
    with patch.dict(sys.modules, modules), patch("os.makedirs"):
        runpy.run_path(str(BENCHMARK), run_name="__main__")

    assert [info.samplerate for info in segments] == [8000, 8000, 16000, 24000]
    assert all(info.duration == 1 for info in segments)
