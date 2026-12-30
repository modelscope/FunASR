"""The Nano scoring formatter must keep the digits of a transcript."""

import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPTS = [
    ROOT / "examples/industrial_data_pretraining/fun_asr_nano/tools/format5res.py",
    ROOT / "funasr/models/fun_asr_nano/tools/format5res.py",
]


@pytest.fixture(params=SCRIPTS, ids=["example", "package"])
def script(request):
    return str(request.param)


def test_digits_match_their_chinese_numerals(script):
    all_convert = runpy.run_path(script)["all_convert"]
    for digit, numeral in enumerate("零一二三四五六七八九"):
        assert all_convert(f"第{digit}章") == all_convert(f"第{numeral}章") == f"第 {digit} 章"


def test_command_line_keeps_digits(script, tmp_path, monkeypatch, capsys):
    result = tmp_path / "result.txt"
    # The script opens the file with the locale encoding, so keep the input ASCII.
    result.write_text("utt1.wav\troom 3456789\n", encoding="ascii")
    monkeypatch.setattr(sys, "argv", [script, str(result)])
    runpy.run_path(script, run_name="__main__")
    assert capsys.readouterr().out == " room 3 4 5 6 7 8 9 (utt1)\n"
