import pynini
from fun_text_processing.text_normalization.zh.graph_utils import (
    FUN_CHAR,
    FUN_DIGIT,
    GraphFst,
    insert_space,
)
from fun_text_processing.text_normalization.zh.taggers.cardinal import Cardinal
from fun_text_processing.text_normalization.zh.utils import get_abs_path
from pynini.lib import pynutil


class Date(GraphFst):
    """
    2002年       -> tokens { date { year: "2002" } }
    2002-01-28   -> tokens { date { year: "2002" month: "01" day: "28"} }
    2002/01/28   -> tokens { date { year: "2002" month: "01" day: "28"} }
    2002.01.28   -> tokens { date { year: "2002" month: "01" day: "28"} }
    2002/02      -> tokens { date { year: "2002" month "02"} }
    02/11        -> tokens { date { year: "02" month "11"} } different with case "fraction 2/11"
    """

    def __init__(self, deterministic: bool = True, lm: bool = False):
        super().__init__(name="date", kind="classify", deterministic=deterministic)
        graph_digit = pynini.string_file(get_abs_path("data/number/digit.tsv"))
        graph_zero = pynini.string_file(get_abs_path("data/number/zero.tsv"))
        year_whitelist = pynini.string_file(get_abs_path("data/date/year_suffix.tsv"))

        delete_date_sign = pynutil.delete("/") | pynutil.delete("-") | pynutil.delete(".")

        # 2012年
        graph_year = graph_digit | graph_zero
        month = (
            graph_digit
            | (pynutil.delete("0") + graph_digit)
            | pynini.string_map([("10", "十"), ("11", "十一"), ("12", "十二")])
        )
        # Only protect year-like prefixes. An unconditional whitelist entry
        # for 人才 or 元月 also blocks quantities in 满30人才开班 and 19元月租.
        recent_year = (pynini.union("19", "20") + FUN_DIGIT**2) @ (graph_year**4)
        year_topic = recent_year + pynini.union("元月", "元年", "人才", "人口普查", "人形机器人", "人均收入")
        # 98年 is a year only when more text or a month follows it, 10年 alone is a duration
        date_type0 = (
            pynutil.insert('year: "')
            + (
                graph_year**4 + "年"
                | year_topic
                | (
                    graph_year ** (2, 3)
                    + "年"
                    + (
                        pynini.difference(FUN_CHAR, pynini.union(year_whitelist, FUN_DIGIT))
                        | (month + "月")
                    )
                )
                # 2000年前 -> 二千年前
                | (Cardinal().graph_cardinal + "年" + pynini.intersect(FUN_CHAR, year_whitelist))
            )
            + pynutil.insert('"')
        )

        year_2_4_digit = pynini.closure(FUN_DIGIT, 2, 4) + delete_date_sign
        year_4_digit = pynini.closure(FUN_DIGIT, 4, 4) + delete_date_sign
        year_2_digit_with_zero = "0" + FUN_DIGIT + delete_date_sign
        month_no_day_with_zero = "0" + FUN_DIGIT
        month_no_day = pynini.closure(FUN_DIGIT, 2, 2)
        month = pynini.closure(FUN_DIGIT, 1, 2) + delete_date_sign
        day = pynini.closure(FUN_DIGIT, 1, 2)

        # 2012/01/28
        date_type1 = (
            pynutil.insert('year: "')
            + year_2_4_digit
            + pynutil.insert('"')
            + insert_space
            + pynutil.insert('month: "')
            + month
            + pynutil.insert('"')
            + insert_space
            + pynutil.insert('day: "')
            + day
            + pynutil.insert('"')
        )

        # 12/01
        date_type2 = (
            pynutil.insert('year: "')
            + year_2_4_digit
            + pynutil.insert('"')
            + insert_space
            + pynutil.insert('month: "')
            + month_no_day_with_zero
            + pynutil.insert('"')
        )

        # 2012/11
        date_type3 = (
            pynutil.insert('year: "')
            + year_4_digit
            + pynutil.insert('"')
            + insert_space
            + pynutil.insert('month: "')
            + month_no_day
            + pynutil.insert('"')
        )

        # 02/05
        date_type4 = (
            pynutil.insert('year: "')
            + year_2_digit_with_zero
            + pynutil.insert('"')
            + insert_space
            + pynutil.insert('month: "')
            + month_no_day
            + pynutil.insert('"')
        )
        # add your date type as date_typex here.
        graph = date_type0 | date_type1 | date_type2 | date_type3 | date_type4

        self.fst = self.add_tokens(graph).optimize()
