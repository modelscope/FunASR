"""Tests for speaker diarization segment smoothing."""

import importlib
import sys
import types

import pytest


@pytest.fixture(scope="module")
def smooth():
    pytest.importorskip("librosa")
    pytest.importorskip("torch")

    # speaker_utils imports funasr.utils.modelscope_file, which is no longer in
    # the tree; stub it so the module can be imported for these tests.
    modelscope_file = types.ModuleType("funasr.utils.modelscope_file")
    modelscope_file.File = object
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setitem(sys.modules, "funasr.utils.modelscope_file", modelscope_file)
        speaker_utils = importlib.import_module("funasr.utils.speaker_utils")
        yield speaker_utils.smooth
        funasr_utils = importlib.import_module("funasr.utils")
        monkeypatch.delattr(funasr_utils, "speaker_utils", raising=False)
    sys.modules.pop("funasr.utils.speaker_utils", None)


def test_smooth_keeps_single_short_segment(smooth):
    assert smooth([[0.0, 0.5, 0]]) == [[0.0, 0.5, 0]]


def test_smooth_accepts_empty_segments(smooth):
    assert smooth([]) == []


def test_smooth_keeps_single_long_segment(smooth):
    assert smooth([[0.123, 2.567, 0]]) == [[0.123, 2.567, 0]]


def test_smooth_reassigns_short_first_segment_to_neighbor(smooth):
    assert smooth([[0.0, 0.5, 0], [0.5, 2.0, 1]]) == [[0.0, 2.0, 1]]
