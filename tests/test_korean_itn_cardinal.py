import pytest


def test_native_korean_twelve_has_only_one_cardinal_reading():
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    from pynini.lib import rewrite

    from fun_text_processing.inverse_text_normalization.ko.taggers.cardinal import CardinalFst

    graph = CardinalFst().fst
    assert rewrite.rewrites("열둘", graph) == ['cardinal { integer: "12" }']
    assert rewrite.rewrites("스물일곱", graph) == ['cardinal { integer: "27" }']


@pytest.mark.parametrize(
    "spoken,written",
    [
        ("십이", "12"),
        ("이백삼십사", "234"),
        ("이백일", "201"),
        ("이천오", "2005"),
        ("이천이십삼", "2023"),
        ("이만 오", "20005"),
        ("칠십이만 팔백삼십", "720830"),
        ("일일구", "119"),
        ("삼조 이천억 오", "3조2000억5"),
    ],
)
def test_sino_korean_number_has_only_one_cardinal_reading(spoken, written):
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    from pynini.lib import rewrite

    from fun_text_processing.inverse_text_normalization.ko.taggers.cardinal import CardinalFst

    assert rewrite.rewrites(spoken, CardinalFst().fst) == [f'cardinal {{ integer: "{written}" }}']


@pytest.mark.parametrize(
    "spoken,written",
    [
        ("일 일구", "119"),
        ("일일 구", "119"),
        ("이천영오", "2005"),
        ("이백영일 원", "₩201"),
        ("이만영오백", "20500"),
        ("이만 영오", "20005"),
        ("십이", "12"),
        ("이십 삼", "20 3"),
    ],
)
def test_digits_and_spoken_zeros_in_the_full_normalizer(spoken, written):
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    from fun_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer

    assert InverseNormalizer(lang="ko").inverse_normalize(spoken, verbose=False) == written
