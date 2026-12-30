import pytest


@pytest.fixture(scope="module")
def normalizer():
    pytest.importorskip("pynini")
    from fun_text_processing.text_normalization.normalize import Normalizer

    return Normalizer(input_case="cased", lang="zh")


@pytest.mark.parametrize(
    "written,spoken",
    [
        ("1500个", "一千五百个"),
        ("1234米", "一千二百三十四米"),
        ("1,234米", "一千二百三十四米"),
        ("21234个", "二万一千二百三十四个"),
        ("1005个", "一千零五个"),
    ],
)
def test_thousands_do_not_need_a_comma(normalizer, written, spoken):
    assert normalizer.normalize(written, verbose=False) == spoken


@pytest.mark.parametrize(
    "written,spoken",
    [
        ("100元", "一百元"),
        ("15000元", "一万五千元"),
        ("5角", "五角"),
        ("10点30分", "十点三十分"),
        ("38.5度", "三十八点五度"),
        ("1234人", "一千二百三十四人"),
        ("5min", "五分钟"),
    ],
)
def test_common_units_read_the_number_as_a_quantity(normalizer, written, spoken):
    assert normalizer.normalize(written, verbose=False) == spoken


@pytest.mark.parametrize(
    "written,spoken",
    [
        ("20-30人", "二十到三十人"),
        ("1,000-2,000元", "一千到二千元"),
        ("5~10度", "五到十度"),
        ("周一-5人", "周一-五人"),
        ("2024元旦", "二零二四元旦"),
        ("2025元宵节", "二零二五元宵节"),
        ("2024人工智能大会", "二零二四人工智能大会"),
        ("1234人工作", "一千二百三十四人工作"),
        ("2024元月", "二零二四元月"),
        ("2024元宇宙大会", "二零二四元宇宙大会"),
        ("2025元数据标准", "二零二五元数据标准"),
        ("2024人文论坛", "二零二四人文论坛"),
        ("2024人机交互大会", "二零二四人机交互大会"),
        ("2024人民大会堂", "二零二四人民大会堂"),
        ("30人民币", "三十人民币"),
        ("1000人参加", "一千人参加"),
    ],
)
def test_common_units_in_ranges_and_words(normalizer, written, spoken):
    assert normalizer.normalize(written, verbose=False) == spoken


@pytest.mark.parametrize(
    "written,spoken",
    [
        ("2024人口普查", "二零二四人口普查"),
        ("2024人形机器人大会", "二零二四人形机器人大会"),
        ("2024人均收入", "二零二四人均收入"),
        ("2024人参加大会", "二千零二十四人参加大会"),
        ("2024元人民币", "二千零二十四元人民币"),
        ("满30人才开班", "满三十人才开班"),
        ("套餐19元月租", "套餐十九元月租"),
        ("199元年费", "一百九十九元年费"),
        ("2024人才招聘会", "二零二四人才招聘会"),
        ("2024元年", "二零二四元年"),
        ("1000人才开班", "一千人才开班"),
        ("20~30人才开团", "二十到三十人才开团"),
    ],
)
def test_years_and_quantities_before_overlapping_words(normalizer, written, spoken):
    assert normalizer.normalize(written, verbose=False) == spoken
