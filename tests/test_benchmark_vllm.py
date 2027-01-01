"""Exercise the vLLM benchmark's segment handoff without downloading a model."""

import json
import runpy
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf


BENCHMARK = Path(__file__).resolve().parents[1] / "benchmark_vllm.py"


@pytest.mark.parametrize("skip_pytorch", [False, True])
@pytest.mark.parametrize("matched", [False, True])
def test_empty_inputs_stop_before_model_loading(tmp_path, monkeypatch, skip_pytorch, matched):
    manifest = tmp_path / "labels.json"
    manifest.write_text(json.dumps([{"id": 0, "ref": "test"}]), encoding="utf-8")
    if matched:
        sf.write(tmp_path / "000.wav", np.zeros(16000), 16000)

    funasr = MagicMock()
    funasr.AutoModel.return_value.generate.return_value = [{"value": [[0, 500]]}]
    engine = MagicMock()
    argv = [str(BENCHMARK), "--model", "test", "--audio-dir", str(tmp_path),
            "--label-json", str(manifest), "--device", "cpu"]
    if skip_pytorch:
        argv.append("--skip-pytorch")
    monkeypatch.setattr(sys, "argv", argv)
    modules = {"funasr": funasr, "funasr.auto.auto_model_vllm": engine,
               "torch": MagicMock(), "kaldialign": MagicMock()}
    message = "No usable VAD segments" if matched else "No matching audio files"
    with patch.dict(sys.modules, modules), pytest.raises(SystemExit, match=message):
        runpy.run_path(str(BENCHMARK), run_name="__main__")

    assert funasr.AutoModel.call_count == int(matched)
    engine.AutoModelVLLM.assert_not_called()


@pytest.mark.parametrize("skip_pytorch", [False, True])
def test_mixed_inputs_keep_file_reference_mapping(tmp_path, monkeypatch, skip_pytorch, capsys):
    for index in (0, 1):
        sf.write(tmp_path / f"{index:03d}.wav", np.zeros(16000), 16000)
    manifest = tmp_path / "labels.json"
    manifest.write_text(json.dumps([
        {"id": 0, "ref": "A"}, {"id": 1, "ref": "B"}, {"id": 2, "ref": "C"},
    ]), encoding="utf-8")
    funasr = MagicMock()
    vad = funasr.AutoModel.return_value
    vad.generate.side_effect = [[{"value": []}], [{"value": [[0, 1000]]}]]
    native = MagicMock()
    native.generate.return_value = [{"text": "B"}]
    funasr.AutoModel.side_effect = [vad, native]
    engine = MagicMock()
    engine.AutoModelVLLM.return_value.generate.return_value = [{"text": "B"}]
    align = MagicMock()
    align.align.side_effect = lambda ref, hyp, _: list(zip(ref, hyp)) if hyp else [(c, '*') for c in ref]
    argv = [str(BENCHMARK), "--model", "test", "--audio-dir", str(tmp_path),
            "--label-json", str(manifest), "--device", "cpu"]
    if skip_pytorch:
        argv.append("--skip-pytorch")
    monkeypatch.setattr(sys, "argv", argv)
    modules = {"funasr": funasr, "funasr.auto.auto_model_vllm": engine,
               "torch": MagicMock(), "kaldialign": align}
    with patch.dict(sys.modules, modules):
        runpy.run_path(str(BENCHMARK), run_name="__main__")

    output = capsys.readouterr().out
    assert "Dataset: 2 files" in output
    assert output.count("CER: 50.00%") == (1 if skip_pytorch else 2)
    assert engine.AutoModelVLLM.return_value.generate.call_count == 2
    assert native.generate.call_count == (0 if skip_pytorch else 2)
    assert align.align.call_args_list == [((list(ref), list(hyp), '*'), {})
                                          for _ in range(1 if skip_pytorch else 2)
                                          for ref, hyp in [("A", ""), ("B", "B")]]


@pytest.mark.parametrize("skip_pytorch, fail_inference", [(True, False), (False, False), (False, True)])
def test_segments_keep_the_source_sample_rate(tmp_path, monkeypatch, skip_pytorch, fail_inference):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    labels = []
    for index, rate in enumerate((8000, 16000, 24000)):
        sf.write(tmp_path / f"{index:03d}.wav", np.zeros(2 * rate), rate)
        labels.append({"id": index, "ref": "test"})
    manifest = tmp_path / "labels.json"
    manifest.write_text(json.dumps(labels), encoding="utf-8")

    # Two segments from one recording keep the segment and file indices distinct.
    funasr = MagicMock()
    vad = MagicMock()
    vad.generate.side_effect = [
        [{"value": [[0, 1000], [1000, 2000]]}],
        [{"value": [[0, 1000]]}],
        [{"value": [[500, 1500]]}],
    ]
    native = MagicMock()
    native.generate.return_value = [{"text": "test"}]
    funasr.AutoModel.side_effect = [vad, native]
    torch = MagicMock()
    memory_allocated = torch.cuda.memory_allocated
    segments = []

    def transcribe(inputs, **kwargs):
        # The warmup sees one file. Read all final WAVs while inference owns them.
        segments[:] = [sf.info(path) for path in inputs]
        if fail_inference and len(inputs) > 1:
            raise RuntimeError("inference failed")
        return [{"text": "test"} for _ in inputs]

    engine = MagicMock()
    engine.AutoModelVLLM.return_value.generate.side_effect = transcribe
    argv = [
        str(BENCHMARK),
        "--model", "test",
        "--audio-dir", str(tmp_path),
        "--label-json", str(manifest),
        "--device", "cpu",
    ]
    if skip_pytorch:
        argv.append("--skip-pytorch")
    monkeypatch.setattr(sys, "argv", argv)
    modules = {
        "funasr": funasr,
        "funasr.auto.auto_model_vllm": engine,
        "torch": torch,
        "kaldialign": MagicMock(),
    }
    with patch.dict(sys.modules, modules):
        if fail_inference:
            with pytest.raises(RuntimeError, match="inference failed"):
                runpy.run_path(str(BENCHMARK), run_name="__main__")
        else:
            runpy.run_path(str(BENCHMARK), run_name="__main__")

    assert [info.samplerate for info in segments] == [8000, 8000, 16000, 24000]
    assert all(info.duration == 1 for info in segments)
    assert all(not Path(info.name).parent.exists() for info in segments)
    assert torch.cuda.memory_allocated is memory_allocated
