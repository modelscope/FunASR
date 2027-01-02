import pytest


def spell(number):
    """Write a number the Japanese way: 1205 is 千二百五, 12005 is 一万二千五."""
    text = ""
    for value, unit in ((10000, "万"), (1000, "千"), (100, "百"), (10, "十")):
        count, number = divmod(number, value)
        if count > 1 or (count and unit == "万"):
            text += spell(count)
        if count:
            text += unit
    return text + " 一二三四五六七八九"[number].strip()


def test_spelled_numbers_keep_their_value():
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    from pynini.lib import rewrite

    from fun_text_processing.inverse_text_normalization.ja.taggers.cardinal import CardinalFst

    graph = CardinalFst().graph_no_exception
    numbers = [number for number in range(1, 10000, 7) if number != 1000]
    numbers += [10001, 10010, 10011, 10500, 11000, 11001, 20045, 105000, 305000]
    numbers += [1200000, 1200003, 12000000, 12003004]
    readings = {number: rewrite.top_rewrite(spell(number), graph) for number in numbers}
    assert readings == {number: str(number) for number in numbers}


@pytest.fixture(scope="module")
def normalizer():
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    from fun_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer

    return InverseNormalizer(lang="ja")


@pytest.mark.parametrize(
    "spoken,written",
    [
        ("二百二号室", "202号室"),
        ("三百五円", "305円"),
        ("六百七パーセント", "607%"),
        ("第二百一", "第201"),
        ("千二百円", "1200円"),
        ("千二百万円", "1200万円"),
        ("二千円", "2000円"),
        ("二千五年四月", "2005年4月"),
        ("三万二円", "30002円"),
        ("一万千円", "11000円"),
        ("百二十万キロ", "1200000kg"),
        # a single 千 is often part of a name or of 数千
        ("千葉県", "千葉県"),
        ("数千人", "数千人"),
    ],
)
def test_numbers_in_the_full_normalizer(normalizer, spoken, written):
    assert normalizer.inverse_normalize(spoken, verbose=False) == written
