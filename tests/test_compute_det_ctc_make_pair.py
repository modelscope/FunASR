"""Offline regression tests for waveform/transcript pairing."""

import ast
import logging
from pathlib import Path

import pytest


@pytest.fixture
def make_pair():
    # Compile the real function without importing optional audio dependencies.
    path = Path(__file__).resolve().parents[1] / "funasr/utils/compute_det_ctc.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "make_pair"
    )
    namespace = {"logging": logging}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["make_pair"]


@pytest.mark.parametrize(
    ("key", "line", "expected"),
    [
        ("1", "1 turn on light 1", "turn on light 1"),
        ("go", "go go go forward", "go go forward"),
        ("go", "go going forward", "going forward"),
        ("utt", "  utt   turn  on   light  \n", "turn  on   light"),
        ("utt", "\tutt\t turn\ton  light\t\n", "turn\ton  light"),
    ],
)
def test_make_pair_preserves_transcript(make_pair, key, line, expected):
    assert make_pair([f"{key} /audio.wav"], [line]) == [
        dict(key=key, txt=expected, wav="/audio.wav", sample_rate=16000)
    ]


def test_make_pair_keeps_the_complete_waveform_path(make_pair):
    assert make_pair(
        ["  a\t  sample set/clip  1.wav  ", "b plain.wav", "bad", "c cat clip.wav |"],
        ["a turn on the light", "b hello", "bad missing path", "c command"],
    ) == [
        dict(key="a", txt="turn on the light", wav="sample set/clip  1.wav", sample_rate=16000),
        dict(key="b", txt="hello", wav="plain.wav", sample_rate=16000),
    ]


def test_make_pair_ignores_blank_waveform_records(make_pair):
    assert make_pair(["", "  \t  "], ["a hello"]) == []


def test_make_pair_skips_invalid_and_unmatched_transcripts(make_pair):
    assert make_pair(
        ["empty /empty.wav", "missing /missing.wav", "valid /valid.wav"],
        ["", "empty\t  ", "valid hello world"],
    ) == [dict(key="valid", txt="hello world", wav="/valid.wav", sample_rate=16000)]
