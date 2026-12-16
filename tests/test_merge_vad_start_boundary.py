from funasr.utils.vad_utils import merge_vad


def test_merge_vad_keeps_first_detected_start():
    segments = [[1000, 2000], [3000, 4000]]

    assert merge_vad(segments, max_length=15000) == [[1000, 4000]]


def test_merge_vad_keeps_first_detected_start_with_many_segments():
    segments = [[1000, 2000], [3000, 4000], [5000, 6000]]

    assert merge_vad(segments, max_length=20000) == [[1000, 6000]]
