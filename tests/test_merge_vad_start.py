"""merge_vad keeps the leading silence out of the first merged segment."""

from funasr.utils.vad_utils import merge_vad


def test_merge_vad_starts_at_the_first_segment():
    assert merge_vad([[10000, 11000], [12000, 13000]]) == [[10000, 13000]]


def test_merge_vad_from_zero_is_unchanged():
    assert merge_vad([[0, 1000], [2000, 3000]]) == [[0, 3000]]


def test_merge_vad_keeps_short_speech_at_the_limit():
    segments = [[10000, 10300], [25000, 25100]]
    assert merge_vad(segments, min_length=500) == [[10000, 25000], [25000, 25100]]


def test_merge_vad_keeps_speech_equal_to_min_length():
    segments = [[10000, 10300], [25000, 25100]]
    assert merge_vad(segments, min_length=300) == [[10000, 10300], [10300, 25100]]


def test_merge_vad_keeps_short_speech_across_a_long_gap():
    segments = [[10000, 10300], [30000, 30500]]
    merged = merge_vad(segments, min_length=500)
    assert merged[0] == segments[0]
    assert merged[-1] == segments[-1]


def test_merge_vad_does_not_add_an_empty_segment_at_the_limit():
    assert merge_vad([[10000, 25000], [25100, 26000]]) == [[10000, 25000], [25000, 26000]]
