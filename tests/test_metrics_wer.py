import builtins
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from funasr.metrics.wer import compute_wer, compute_wer_by_line, print_cer_detail

# Standalone copies of compute_wer_by_line kept for the runtime bundles and the
# Aishell examples. They duplicate the helper instead of importing it, so they
# need the same boundary coverage as the library version.
DUPLICATE_WER_HELPERS = [
    "runtime/python/utils/compute_wer.py",
    "runtime/python/libtorch/funasr_torch/utils/compute_wer.py",
    "examples/aishell/paraformer/utils/compute_wer.py",
    "examples/aishell/e_paraformer/utils/compute_wer.py",
]


def _load_helper(relative_path):
    path = Path(__file__).resolve().parent.parent / relative_path
    spec = importlib.util.spec_from_file_location(
        f"dup_{relative_path.replace('/', '_').removesuffix('.py')}", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lcbnet_alignment_preserves_tokens_and_tie_order():
    helper = _load_helper("examples/industrial_data_pretraining/lcbnet/compute_wer_details.py")
    calculator = helper.Calculator()
    code = helper.Code

    ref = ["a", "b"]
    hyp = ["b", "a"]
    result = calculator.calculate(ref, hyp)
    assert result["lab"] == ["", "a", "b"]
    assert result["rec"] == ["b", "a", ""]
    assert result["code"] == [code.insertion, code.match, code.deletion]
    assert ref == ["a", "b"]
    assert hyp == ["b", "a"]

    biased = calculator.calculate(ref, ["<BIAS>a", "x"])
    assert biased["rec"] == ["<BIAS>a", "x"]
    assert biased["code"] == [code.match, code.substitution]
    assert calculator.overall() == {"all": 4, "cor": 2, "sub": 1, "ins": 1, "del": 1}


def test_lcbnet_alignment_edges_across_utterances():
    helper = _load_helper("examples/industrial_data_pretraining/lcbnet/compute_wer_details.py")
    calculator = helper.Calculator()
    assert calculator.calculate(["a", "b"], [])["code"] == [helper.Code.deletion] * 2
    assert calculator.calculate([], ["a", "b"])["code"] == [helper.Code.insertion] * 2
    assert calculator.calculate([], [])["code"] == []
    assert calculator.cluster(["a"]) == {"all": 1, "cor": 0, "sub": 0, "ins": 1, "del": 1}


@pytest.mark.parametrize("relative_path", DUPLICATE_WER_HELPERS)
def test_duplicate_wer_helpers_handle_inputs_at_the_int16_boundary(relative_path):
    helper = _load_helper(relative_path)

    out_item = helper.compute_wer_by_line(["a"] * 32768, ["a"])

    assert out_item["nwords"] == 1
    assert out_item["cor"] == 1
    assert out_item["wrong"] == 32767
    assert out_item["ins"] == 32767


@pytest.mark.parametrize("relative_path", DUPLICATE_WER_HELPERS)
def test_duplicate_wer_helpers_agree_with_the_library(relative_path):
    helper = _load_helper(relative_path)

    for hyp, ref in [
        (["a", "b", "c"], ["a", "x", "c"]),
        (["uh"], []),
        (["the", "cat", "sat"], ["the", "cat", "sat", "down"]),
        # Transposition must not reverse the insertion/deletion tie break.
        (list("aba"), list("bcab")),
        (list("bcab"), list("aba")),
        ([], ["unheard"]),
    ]:
        actual = helper.compute_wer_by_line(hyp, ref)
        expected = compute_wer_by_line(hyp, ref)
        assert actual == expected
        assert type(actual["wrong"]) is type(expected["wrong"])


def test_cer_detail_for_empty_reference_does_not_divide_by_zero():
    out_item = compute_wer_by_line(["uh"], [])

    assert out_item["nwords"] == 0
    assert out_item["ins"] == 1
    assert print_cer_detail(out_item).endswith("corr:0.00%,cer:100.00%")


@pytest.mark.parametrize(
    "hyp, ref, cor, ins, deletions, sub",
    [
        ("ab", "ba", 0, 0, 0, 2),
        ("aba", "bcab", 2, 1, 2, 0),
        ("bcab", "aba", 1, 1, 0, 2),
        ("abc", "bca", 2, 1, 1, 0),
        (["", "\0", ""], ["\0", "", "\0"], 2, 1, 1, 0),
    ],
)
def test_wer_preserves_edit_breakdown_for_tied_alignments(hyp, ref, cor, ins, deletions, sub):
    # Both directions have the same distance but can choose different alignments.
    assert compute_wer_by_line(list(hyp), list(ref)) == {
        "nwords": len(ref),
        "cor": cor,
        "wrong": ins + deletions + sub,
        "ins": ins,
        "del": deletions,
        "sub": sub,
    }


def test_wer_by_line_handles_inputs_at_the_int16_boundary():
    # 32768 tokens used to raise OverflowError: the cost matrix was int16, so
    # initialising its first row/column could not store the index 32768.
    out_item = compute_wer_by_line(["a"] * 32768, ["a"])

    assert out_item["nwords"] == 1
    assert out_item["cor"] == 1
    assert out_item["wrong"] == 32767
    assert out_item["ins"] == 32767


@pytest.mark.parametrize("swap", [False, True])
def test_wer_edits_at_both_ends_of_a_long_match(swap):
    middle = ["word"] * 1000
    hyp = ["extra", "a", "b", "c", *middle, "new"]
    ref = ["b", "c", "a", *middle, "old"]
    if swap:
        hyp, ref = ref, hyp

    assert compute_wer_by_line(hyp, ref) == {
        "nwords": len(ref),
        "cor": len(middle) + 2,
        "wrong": 4,
        "ins": 1 + int(not swap),
        "del": 1 + int(swap),
        "sub": 1,
    }


def test_wer_by_line_handles_a_long_reference_at_the_int16_boundary():
    out_item = compute_wer_by_line(["a"], ["a"] * 32768)

    assert out_item["nwords"] == 32768
    assert out_item["cor"] == 1
    assert out_item["wrong"] == 32767
    assert out_item["del"] == 32767


@pytest.mark.parametrize("relative_path", [None, *DUPLICATE_WER_HELPERS])
def test_compute_wer_scores_all_utterances_when_one_reference_is_empty(
    tmp_path, relative_path
):
    scorer = (
        compute_wer if relative_path is None else _load_helper(relative_path).compute_wer
    )
    ref_file = tmp_path / "ref.txt"
    hyp_file = tmp_path / "hyp.txt"
    cer_file = tmp_path / "out.wer"
    ref_file.write_text("utt1 the cat sat\nutt2\nutt3 good morning\nutt4\n", encoding="utf-8")
    hyp_file.write_text("utt1 the cat sat\nutt2 uh\nutt3 good morning\nutt4\n", encoding="utf-8")

    scorer(str(ref_file), str(hyp_file), str(cer_file))

    report = cer_file.read_text(encoding="utf-8")
    assert "utt2(nwords=0,cor=0,ins=1,del=0,sub=0) corr:0.00%,cer:100.00%" in report
    assert "utt3(nwords=2,cor=2,ins=0,del=0,sub=0) corr:100.00%,cer:0.00%" in report
    assert "utt4(nwords=0,cor=0,ins=0,del=0,sub=0) corr:0.00%,cer:0.00%" in report
    assert "%WER 20.0 [ 1 / 5, 1 ins, 0 del, 0 sub ]" in report
    assert "%SER 25.0 [ 1 / 4 ]" in report


def _write_summary_fixture(tmp_path):
    # utt2 has a reference but no hypothesis; utt9 has a hypothesis but no
    # reference. Neither can be scored.
    ref_file = tmp_path / "ref.txt"
    hyp_file = tmp_path / "hyp.txt"
    ref_file.write_text("utt1 the cat sat\nutt2 hello world\nutt3 good morning\n", encoding="utf-8")
    hyp_file.write_text(
        "utt1 the cat sat\nutt3 good morning\nutt9 stray output\n", encoding="utf-8"
    )
    return ref_file, hyp_file, tmp_path / "out.wer"


def test_compute_wer_summary_counts_references_missing_from_hyp(tmp_path):
    ref_file, hyp_file, cer_file = _write_summary_fixture(tmp_path)

    compute_wer(str(ref_file), str(hyp_file), str(cer_file))

    report = cer_file.read_text(encoding="utf-8")
    assert "%SER 0.0 [ 0 / 2 ]" in report
    assert "Scored 2 sentences, 1 not present in hyp." in report


@pytest.mark.parametrize("relative_path", DUPLICATE_WER_HELPERS)
def test_duplicate_wer_helpers_count_references_missing_from_hyp(relative_path, tmp_path):
    helper = _load_helper(relative_path)
    ref_file, hyp_file, cer_file = _write_summary_fixture(tmp_path)

    helper.compute_wer(str(ref_file), str(hyp_file), str(cer_file))

    report = cer_file.read_text(encoding="utf-8")
    assert "Scored 2 sentences, 1 not present in hyp." in report


@pytest.mark.parametrize("relative_path", [None, *DUPLICATE_WER_HELPERS])
@pytest.mark.parametrize("blank_in", ["ref", "hyp"])
def test_compute_wer_ignores_blank_lines(tmp_path, relative_path, blank_in):
    scorer = compute_wer if relative_path is None else _load_helper(relative_path).compute_wer
    for name in ("ref", "hyp"):
        separator = "\n \t\n" if name == blank_in else ""
        (tmp_path / name).write_text(f"utt1 hello\n{separator}utt2\n", encoding="utf-8")
    report = tmp_path / "out.wer"

    scorer(str(tmp_path / "ref"), str(tmp_path / "hyp"), str(report))

    output = report.read_text(encoding="utf-8")
    assert "%WER 0.0 [ 0 / 1, 0 ins, 0 del, 0 sub ]" in output
    assert "Scored 2 sentences, 0 not present in hyp." in output


@pytest.mark.parametrize("relative_path", [None, *DUPLICATE_WER_HELPERS])
@pytest.mark.parametrize("bom_in", ["ref", "hyp"])
def test_compute_wer_matches_first_utterance_with_utf8_bom(tmp_path, relative_path, bom_in):
    scorer = compute_wer if relative_path is None else _load_helper(relative_path).compute_wer
    for name, first in (("ref", "cat"), ("hyp", "bat")):
        encoding = "utf-8-sig" if name == bom_in else "utf-8"
        (tmp_path / name).write_text(f"utt1 {first}\nutt2 dog\n", encoding=encoding)
    report = tmp_path / "out.wer"

    scorer(str(tmp_path / "ref"), str(tmp_path / "hyp"), str(report))

    output = report.read_text(encoding="utf-8")
    assert "%WER 50.0 [ 1 / 2, 0 ins, 0 del, 1 sub ]" in output
    assert "Scored 2 sentences, 0 not present in hyp." in output


# cp936 cannot decode these lines. cp1252 can, but it reads byte 0xA0 in 校 and 习 as a
# space, which used to change the score without an error.
@pytest.mark.parametrize("relative_path", [None, *DUPLICATE_WER_HELPERS])
@pytest.mark.parametrize("code_page", ["cp936", "cp1252"])
def test_compute_wer_uses_utf8_on_windows(tmp_path, monkeypatch, relative_path, code_page):
    scorer = compute_wer if relative_path is None else _load_helper(relative_path).compute_wer
    (tmp_path / "ref").write_text("utt1 我 想 去 学 校\n", encoding="utf-8")
    (tmp_path / "hyp").write_text("utt1 我 想 去 学 习\n", encoding="utf-8")
    report = tmp_path / "out.wer"
    real_open = builtins.open

    def windows_open(file, mode="r", *args, **kwargs):
        # Simulate Windows: text mode without an explicit encoding uses the code page.
        if "b" not in mode and kwargs.get("encoding") is None and len(args) < 2:
            kwargs["encoding"] = code_page
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", windows_open)

    scorer(str(tmp_path / "ref"), str(tmp_path / "hyp"), str(report))

    output = report.read_text(encoding="utf-8")
    assert "%WER 20.0 [ 1 / 5, 0 ins, 0 del, 1 sub ]" in output
    assert "校" in output and "习" in output


@pytest.mark.parametrize(
    ("ocr", "empty_group"),
    [("u1 甲", None), ("u1", "B-WER"), ("u1 甲乙", "U-WER")],
)
def test_lcbnet_summary_without_baseline(tmp_path, ocr, empty_group):
    scorer = Path(__file__).resolve().parents[1] / (
        "examples/industrial_data_pretraining/lcbnet/compute_wer_details.py"
    )
    reference = tmp_path / "reference text"
    reference.write_text("u1 甲乙\n", encoding="utf-8")
    hints = tmp_path / "hints"
    hints.write_text(ocr + "\n", encoding="utf-8")
    hypothesis = tmp_path / "hyp"
    hypothesis.write_text("u1 甲丙\n", encoding="utf-8")

    def report(verbosity, name):
        return subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(scorer),
                "--ref",
                str(reference),
                "--ref_ocr",
                str(hints),
                "--rec_name",
                name,
                "--rec_file",
                str(hypothesis),
                "--verbose",
                str(verbosity),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout

    summary = report(0, "base")
    assert "base Overall -> 50.00 %" in summary
    assert "WER: error_rate=50.0000, ref_words=2, subs=1" in summary
    assert "hotword: tp:" in summary
    assert "utt:" not in summary and "lab:" not in summary and "ocr:" not in summary
    if empty_group:
        assert f"{empty_group}: error_rate=N/A, ref_words=0" in summary

    detailed = report(1, "hot")
    assert "utt: u1" in detailed and "WER(hot): 50.00 %" in detailed
    assert "helps" not in detailed and "hurts" not in detailed
    assert detailed.split("hot Overall ->", 1)[1].strip() == summary.split(
        "base Overall ->", 1
    )[1].strip()
