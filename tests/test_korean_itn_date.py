import pytest


def test_all_day_is_not_a_calendar_date():
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    from fun_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer

    normalizer = InverseNormalizer(lang="ko")
    assert normalizer.inverse_normalize("하루 종일", verbose=False) == "하루 종일"
    assert normalizer.inverse_normalize("삼월 하루 출발", verbose=False) == "03월 01일 출발"
