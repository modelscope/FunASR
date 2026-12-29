"""Tests for speaker diarization segment smoothing."""

import wave

import pytest

pytest.importorskip("librosa")
pytest.importorskip("torch")

from funasr.utils.speaker_utils import smooth, sv_preprocess


def test_smooth_keeps_single_short_segment():
    assert smooth([[0.0, 0.5, 0]]) == [[0.0, 0.5, 0]]


def test_smooth_accepts_empty_segments():
    assert smooth([]) == []


def test_smooth_keeps_single_long_segment():
    assert smooth([[0.123, 2.567, 0]]) == [[0.123, 2.567, 0]]


def test_smooth_reassigns_short_first_segment_to_neighbor():
    assert smooth([[0.0, 0.5, 0], [0.5, 2.0, 1]]) == [[0.0, 2.0, 1]]


def test_sv_preprocess_reads_local_audio(tmp_path):
    path = tmp_path / "speaker.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 22050, 0, "NONE", ""))
        output.writeframes(b"\x00\x40" * 1024)

    (audio,) = sv_preprocess([str(path)])
    assert audio.tolist() == [0.5] * 1024


@pytest.mark.parametrize(
    "dtype,value",
    [("int16", 16384), ("int32", 1073741824), ("int64", 4611686018427387904)],
)
def test_sv_preprocess_scales_integer_pcm_by_dtype(dtype, value):
    import numpy as np

    (audio,) = sv_preprocess([np.array([value], dtype=dtype)])
    assert audio.tolist() == [0.5]
