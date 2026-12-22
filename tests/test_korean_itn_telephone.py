import pytest


def test_korean_ipv4_with_zero_in_first_octet():
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    from pynini.lib import rewrite

    from fun_text_processing.inverse_text_normalization.ko.taggers.cardinal import CardinalFst
    from fun_text_processing.inverse_text_normalization.ko.taggers.telephone import TelephoneFst

    graph = TelephoneFst(CardinalFst()).fst
    with pytest.raises(rewrite.Error, match="Composition failure"):
        rewrite.rewrites("영점일", graph)
    assert rewrite.rewrites("이영삼점영점일일삼점일", graph) == [
        'telephone { number_part: "203.0.113.1" }'
    ]
