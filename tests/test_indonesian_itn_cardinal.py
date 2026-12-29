import pytest


@pytest.fixture(scope="module")
def cardinal():
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    from fun_text_processing.inverse_text_normalization.id.taggers.cardinal import CardinalFst

    return CardinalFst().fst


@pytest.mark.parametrize(
    "spoken,written",
    [
        ("tiga puluh", "30"),
        ("tiga puluh satu", "31"),
        ("seratus tiga puluh", "130"),
        ("tiga puluh satu ribu empat ratus lima puluh satu", "31451"),
        ("tigapuluh", "30"),
        ("tigapuluh satu", "31"),
        ("seratus tigapuluh", "130"),
    ],
)
def test_thirties_are_read_as_tens(cardinal, spoken, written):
    from pynini.lib import rewrite

    assert rewrite.top_rewrite(spoken, cardinal) == f'cardinal {{ integer: "{written}" }}'
