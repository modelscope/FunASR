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


def run_evaluator(tmp_path, reading, *args):
    pytest.importorskip("pynini")
    pytest.importorskip("inflect")
    data = tmp_path / "eval.tsv"
    data.write_text(f"CARDINAL\t20\t{reading}\n<eos>\t<eos>\n", encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "fun_text_processing.inverse_text_normalization.run_evaluate",
            "--input",
            str(data),
            *args,
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("lang,reading", [("ko", "스물"), ("fil", "dalawampu")])
def test_run_evaluate_uses_selected_grammar(tmp_path, lang, reading):
    result = run_evaluator(tmp_path, reading, "--lang", lang, "--cat", "CARDINAL")
    assert result.returncode == 0, result.stderr
    assert "Denormalization\t1.0" in result.stdout.splitlines()


def test_sentence_summary_reports_counts_and_accuracy(tmp_path):
    result = run_evaluator(tmp_path, "twenty")
    assert result.returncode == 0, result.stderr
    rows = [line.split("|") for line in result.stdout.splitlines() if "|" in line]
    table = {label.strip(): (count.strip(), score.strip()) for label, count, score in rows}
    assert table["sent level"] == ("1", "1.0")
    assert table["CARDINAL"] == ("1", "1.0")


@pytest.mark.parametrize("lang,reading", [("ko", "스물!"), ("fil", "dalawampu!")])
def test_filter_uses_the_selected_language(tmp_path, lang, reading):
    result = run_evaluator(tmp_path, reading, "--lang", lang, "--filter", "--cat", "CARDINAL")
    assert result.returncode == 0, result.stderr
    assert "Denormalization\t1.0" in result.stdout.splitlines()


def test_filter_rejects_unsupported_languages_before_evaluation(tmp_path):
    result = run_evaluator(tmp_path, "zwanzig", "--lang", "de", "--filter")
    assert result.returncode == 2
    assert "--filter" in result.stderr and "de" in result.stderr
    assert "Traceback" not in result.stderr
