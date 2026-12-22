"""Exercise the Triton CMVN readers on CPU, without a running Triton server."""

import runpy
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1] / "runtime/triton_gpu"
ONLINE = ROOT / "model_repo_paraformer_large_online/lfr_cmvn_pe"
CMVN = "<AddShift> 2 2\n<LearnRateCoef> 1 [ 1 -2 ]\n<Rescale> 2 2\n<LearnRateCoef> 1 [ 0.5 2 ]\n"


@pytest.fixture(params=["paraformer_large_offline", "sense_voice_small", "paraformer_large_online"])
def reader(request, monkeypatch):
    if request.param == "paraformer_large_online":
        load = runpy.run_path(str(ONLINE / "export_lfr_cmvn_pe_onnx.py"))["load_cmvn"]
        return lambda path: torch.stack(load(path)).numpy(), np.float32

    # Feature extraction and server bindings are not used by WavFrontend.load_cmvn.
    for name in ("triton_python_backend_utils", "kaldifeat", "_kaldifeat"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    path = ROOT / f"model_repo_{request.param}/feature_extractor/1/model.py"
    frontend = runpy.run_path(str(path))["WavFrontend"]
    return lambda path: frontend(cmvn_file=str(path)).cmvn, np.float64


def test_triton_cmvn_skips_blank_lines(reader, tmp_path):
    load, dtype = reader
    path = tmp_path / "blank.mvn"
    path.write_text("\n" + CMVN.replace("\n", "\n \t\n"), encoding="utf-8")
    stats = load(path)
    assert stats.dtype == dtype
    np.testing.assert_array_equal(stats, [[1, -2], [0.5, 2]])


def test_triton_cmvn_preserves_shipped_statistics(reader, tmp_path):
    load, dtype = reader
    shipped = ONLINE / "am.mvn"
    path = tmp_path / "edited.mvn"
    path.write_text("\n\n".join(shipped.read_text(encoding="utf-8").splitlines()), encoding="utf-8")
    original = load(shipped)
    assert original.shape == (2, 560)
    assert original.dtype == dtype
    np.testing.assert_array_equal(load(path), original)


@pytest.mark.parametrize(
    "content",
    ["", " \t\n", "<AddShift> 2 2\n", CMVN.split("<Rescale>")[0] + "<Rescale>\n", CMVN.replace("\n", " ")],
    ids=["empty", "blank", "missing-shift", "missing-rescale", "compact"],
)
def test_triton_cmvn_rejects_incomplete_statistics(reader, tmp_path, content):
    load, _ = reader
    path = tmp_path / "incomplete.mvn"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        load(path)
    assert str(path) in str(error.value)
