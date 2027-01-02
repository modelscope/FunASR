import pytest


@pytest.fixture(scope="module")
def time_graph():
    pytest.importorskip("pynini")
    from fun_text_processing.inverse_text_normalization.ru.taggers.time import TimeFst
    from fun_text_processing.text_normalization.ru.taggers.number_names import get_number_names
    from fun_text_processing.text_normalization.ru.taggers.time import TimeFst as TNTimeFst

    return TimeFst(tn_time=TNTimeFst(number_names=get_number_names(), deterministic=False)).fst


@pytest.mark.parametrize(
    "spoken,minutes",
    [
        ("без пяти минут шесть", "55"),
        ("без восьми минут шесть", "52"),
        ("без восемнадцати минут шесть", "42"),
        ("без двадцати пяти минут шесть", "35"),
    ],
)
def test_minutes_before_the_hour(time_graph, spoken, minutes):
    from pynini.lib import rewrite

    expected = f'time {{ minutes: "{minutes}" hours: "05" }}'
    assert rewrite.top_rewrite(spoken, time_graph) == expected
