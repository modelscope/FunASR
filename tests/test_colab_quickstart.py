"""Exercise the Colab upload and export cells in a reused notebook namespace."""

import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "examples/colab/funasr_quickstart.ipynb"


@pytest.fixture
def notebook(monkeypatch, tmp_path):
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    steps = {
        cell["source"][0].split(".")[0]: "".join(cells[i + 1]["source"])
        for i, cell in enumerate(cells)
        if cell["cell_type"] == "markdown" and cell["source"][0].startswith(("## 3.", "## 4.", "## 5."))
    }
    monkeypatch.chdir(tmp_path)
    colab = ModuleType("google.colab")
    colab.files = Mock()
    downloads = []
    colab.files.download.side_effect = lambda path: downloads.append(
        json.loads(Path(path).read_text(encoding="utf-8"))
    )
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    toolkit = ModuleType("funasr")
    model = Mock()
    model.generate.return_value = [{"text": "公开样例"}]
    toolkit.AutoModel = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "funasr", toolkit)
    state = {"device": "cpu", "json": json}

    def run(step):
        exec(steps[f"## {step}"], state)

    run(3)
    model.generate.return_value = [{"text": "private transcript"}]
    return run, colab.files, model, downloads


def test_sample_can_be_saved_without_an_upload(notebook):
    run, files, model, downloads = notebook
    run(5)
    assert downloads == [[{"text": "公开样例"}]]
    files.upload.assert_not_called()
    assert model.generate.call_count == 1


@pytest.mark.parametrize("retry", ["cancel", "multiple", "upload_error", "inference_error"])
def test_retry_never_exports_the_previous_recording(notebook, retry):
    run, files, model, downloads = notebook
    files.upload.return_value = {"first clip.wav": b"first"}
    run(4)
    run(5)
    assert downloads == [[{"text": "private transcript"}]]
    model.generate.assert_called_with(input="first clip.wav", batch_size_s=60)
    downloads.clear()

    if retry in ("cancel", "multiple"):
        files.upload.return_value = {} if retry == "cancel" else {"a.wav": b"a", "b.wav": b"b"}
        run(4)
        assert model.generate.call_count == 2
    else:
        files.upload.return_value = {"next.wav": b"second"}
        operation = files.upload if retry == "upload_error" else model.generate
        operation.side_effect = RuntimeError("failed")
        with pytest.raises(RuntimeError, match="failed"):
            run(4)
    run(5)
    assert downloads == ([[{"text": "公开样例"}]] if retry == "cancel" else [])


def test_new_recording_can_be_saved_after_cancelling(notebook):
    run, files, model, downloads = notebook
    files.upload.side_effect = [{}, {"new.wav": b"new"}]
    run(4)
    run(5)
    files.download.assert_called_once_with("funasr_sample.json")
    run(4)
    run(5)
    files.download.assert_called_with("funasr_transcript.json")
    assert downloads == [[{"text": "公开样例"}], [{"text": "private transcript"}]]
