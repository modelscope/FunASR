import pytest


@pytest.fixture(scope="module")
def spoken_to_unit():
    pynini = pytest.importorskip("pynini")
    from fun_text_processing.text_normalization.ru.utils import get_abs_path

    return pynini.string_file(get_abs_path("data/measurements.tsv")).invert()


@pytest.mark.parametrize(
    "spoken,unit",
    [
        ("килограмм", "кг"),
        ("килограмма", "кг"),
        ("килограммов", "кг"),
        ("килограммами", "кг"),
        ("грамма", "г"),
        ("миллиграммов", "мг"),
        ("миллилитр", "мл"),
        ("миллилитров", "мл"),
        ("кубических метра", "м³"),
        ("кубических метров", "м³"),
        ("квадратных сантиметра", "см²"),
        ("мегаватт", "МВт"),
    ],
)
def test_unit_names(spoken_to_unit, spoken, unit):
    from pynini.lib import rewrite

    assert rewrite.top_rewrite(spoken, spoken_to_unit) == unit
