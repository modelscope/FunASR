import pytest


def test_native_korean_twelve_has_only_one_cardinal_reading():
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    from pynini.lib import rewrite

    from fun_text_processing.inverse_text_normalization.ko.taggers.cardinal import CardinalFst

    graph = CardinalFst().fst
    assert rewrite.rewrites("열둘", graph) == ['cardinal { integer: "12" }']
    assert rewrite.rewrites("스물일곱", graph) == ['cardinal { integer: "27" }']
