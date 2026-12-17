"""merge_vad keeps the leading silence out of the first merged segment."""

from funasr.utils.vad_utils import merge_vad


def test_merge_vad_starts_at_the_first_segment():
    assert merge_vad([[10000, 11000], [12000, 13000]]) == [[10000, 13000]]


def test_merge_vad_from_zero_is_unchanged():
    assert merge_vad([[0, 1000], [2000, 3000]]) == [[0, 3000]]
