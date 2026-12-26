import runpy
import subprocess
import sys
from pathlib import Path

import pytest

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


@pytest.mark.parametrize("lang,reading", [("ko", "스물"), ("fil", "dalawampu")])
def test_run_evaluate_uses_selected_grammar(tmp_path, lang, reading):
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    data = tmp_path / "eval.tsv"
    data.write_text(f"CARDINAL\t20\t{reading}\n<eos>\t<eos>\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fun_text_processing.inverse_text_normalization.run_evaluate",
            "--lang",
            lang,
            "--input",
            str(data),
            "--cat",
            "CARDINAL",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Denormalization\t1.0" in result.stdout.splitlines()
