import subprocess
import sys
from pathlib import Path

import pytest


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("recipe", ["paraformer", "e_paraformer"])
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], "那边"),
        (["--remove_fillers", "False"], "呃那边"),
        (["--remove_erhua", "0"], "那边儿"),
        (["--remove_fillers", "1", "--remove_erhua", "true"], "那边"),
    ],
)
def test_aishell_normalization_switches(tmp_path, recipe, options, expected):
    script = EXAMPLES / "aishell" / recipe / "utils" / "textnorm_zh.py"
    source, output = tmp_path / "source", tmp_path / "output"
    source.write_text("u1 呃那边儿\n", encoding="utf-8")
    subprocess.run([sys.executable, script, source, output, "--has_key", *options], check=True)
    assert output.read_text(encoding="utf-8") == f"u1\t{expected}\n"


@pytest.mark.parametrize(
    ("options", "summary"), [([], "50.00 % N=2"), (["--char", "false"], "100.00 % N=1")]
)
def test_lcbnet_scoring_unit(tmp_path, options, summary):
    script = EXAMPLES / "industrial_data_pretraining" / "lcbnet" / "compute_wer_details.py"
    ref, hyp = tmp_path / "ref", tmp_path / "hyp"
    ref.write_text("u1 甲乙\n", encoding="utf-8")
    hyp.write_text("u1 甲丙\n", encoding="utf-8")
    report = subprocess.check_output(
        [
            sys.executable, "-X", "utf8", script, "--ref", ref, "--ref_ocr", ref,
            "--rec_name", "base", "--rec_file", hyp, "--verbose", "0", *options,
        ],
        encoding="utf-8",
    )
    assert f"base Overall -> {summary}" in report
