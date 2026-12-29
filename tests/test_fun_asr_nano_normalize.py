"""Nano transcript scoring must work without the optional Japanese frontend."""

import runpy
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


ROOT = Path(__file__).parents[1]
EXAMPLE = ROOT / "examples/industrial_data_pretraining/fun_asr_nano"
PACKAGE = ROOT / "funasr/models/fun_asr_nano"


@pytest.fixture(params=[EXAMPLE, PACKAGE], ids=["example", "package"])
def normalize(request, monkeypatch):
    tools = request.param / "tools"
    monkeypatch.syspath_prepend(str(tools))
    # Keep these tests independent of the optional scoring packages.
    normalizer = Mock(return_value=str.lower)
    with patch.dict(
        sys.modules,
        {
            "pyopenjtalk": None,
            "zhconv": Mock(),
            "whisper_normalizer.basic": Mock(BasicTextNormalizer=normalizer),
            "whisper_normalizer.english": Mock(EnglishTextNormalizer=normalizer),
        },
    ):
        yield runpy.run_path(str(tools / "whisper_mix_normalize.py"))["normalize_text"]


def test_default_scoring_preserves_ids_without_openjtalk(normalize, tmp_path):
    src, dst = tmp_path / "source", tmp_path / "normalized"
    src.write_text("a Hello\nb\n", encoding="utf-8")
    normalize(src, dst)
    assert dst.read_text(encoding="utf-8") == "a\thello\nb\t\n"


def test_kana_dependency_checked_before_opening_output(normalize, tmp_path):
    src, dst = tmp_path / "source", tmp_path / "normalized"
    src.write_text("ja 今日は晴れです\n", encoding="utf-8")
    dst.write_bytes(b"previous score")
    with pytest.raises(ImportError, match="pyopenjtalk-plus"):
        normalize(src, dst, kana=True)
    assert dst.read_bytes() == b"previous score"


def test_kana_converts_only_the_transcript(normalize, tmp_path, monkeypatch):
    src, dst = tmp_path / "source", tmp_path / "normalized"
    src.write_text("ja-1 日本語\n", encoding="utf-8")
    g2p = Mock(return_value="TEST")
    monkeypatch.setitem(sys.modules, "pyopenjtalk", Mock(g2p=g2p))
    normalize(src, dst, kana=True)
    g2p.assert_called_once_with("日本語", kana=True)
    assert dst.read_text(encoding="utf-8") == "ja-1\ttest\n"
