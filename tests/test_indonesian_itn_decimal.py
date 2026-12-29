import pytest


@pytest.fixture(scope="module")
def normalizer():
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    from fun_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer

    return InverseNormalizer(lang="id")


@pytest.mark.parametrize(
    "spoken,written",
    [
        ("tiga koma lima", "3,5"),
        ("nol koma lima", "0,5"),
        ("tiga koma nol lima", "3,05"),
        ("dua belas koma tujuh lima", "12,75"),
        ("kurang dua puluh koma lima", "-20,5"),
        ("dua belas koma lima juta", "12,5 juta"),
        ("apel koma jeruk", "apel koma jeruk"),
        ("tiga koma lima persen", "3,5%"),
        ("tiga point lima", "3,5"),
        ("dua koma tiga koma empat", "2,3,4"),
        ("a koma b at c dot c o m", "a,b@c.com"),
    ],
)
def test_koma_separates_the_decimals(normalizer, spoken, written):
    assert normalizer.inverse_normalize(spoken, verbose=False) == written
