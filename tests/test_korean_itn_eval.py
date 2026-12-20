import runpy
from pathlib import Path

from fun_text_processing.text_normalization.data_loader_utils import Instance


def test_cardinal_preserves_hangul_and_strips_punctuation():
    # The standalone cleaner does not need the Korean package's Pynini grammars.
    root = Path(__file__).resolve().parents[1]
    script = root / "fun_text_processing/inverse_text_normalization/ko/clean_eval_data.py"
    filter_loaded_data = runpy.run_path(str(script))["filter_loaded_data"]
    data = [Instance("CARDINAL", "2,020", "이천 이십!"), Instance("CARDINAL", "20", "twenty.")]

    assert filter_loaded_data(data) == [
        Instance("CARDINAL", "2020", "이천 이십"),
        Instance("CARDINAL", "20", "twenty"),
    ]
