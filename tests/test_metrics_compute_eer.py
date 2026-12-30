import importlib.util
from pathlib import Path

import pytest


def _load_helper():
    path = Path(__file__).resolve().parent.parent / "funasr/metrics/compute_eer.py"
    spec = importlib.util.spec_from_file_location("metrics_compute_eer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (2, 3, 0, 1), (3, 0)])
def test_compute_eer_pairs_scores_with_trials_by_key(tmp_path, order):
    helper = _load_helper()
    trials_file = tmp_path / "trials.txt"
    scores_file = tmp_path / "scores.txt"
    trials_file.write_text(
        "utt1 utt2 target\nutt1 utt3 target\n"
        "utt4 utt2 nontarget\nutt4 utt3 nontarget\n",
        encoding="utf-8",
    )
    scores = ["utt1 utt2 0.9\n", "utt1 utt3 0.8\n", "utt4 utt2 0.2\n", "utt4 utt3 0.1\n"]
    scores_file.write_text("".join(scores[i] for i in order), encoding="utf-8")

    eer, threshold = helper.compute_eer(str(trials_file), str(scores_file))

    assert eer == 0.0


@pytest.mark.parametrize("labels", [[1, 0, 0, 1], [0, 1, 1, 0]])
def test_eer_keeps_equal_error_point_on_straight_roc_segment(labels):
    # At 0.8 exactly one of two targets is missed and one of two non-targets is accepted.
    eer, threshold = _load_helper()._compute_eer(labels, [0.9, 0.8, 0.7, 0.6])

    assert eer == 0.5
    assert threshold == 0.8


def test_compute_eer_raises_for_a_scored_trial_missing_from_trials(tmp_path):
    helper = _load_helper()
    trials_file = tmp_path / "trials.txt"
    scores_file = tmp_path / "scores.txt"
    trials_file.write_text("utt1 utt2 target\n", encoding="utf-8")
    scores_file.write_text("utt1 utt3 0.9\n", encoding="utf-8")

    with pytest.raises(Exception) as exc_info:
        helper.compute_eer(str(trials_file), str(scores_file))

    assert str(exc_info.value) == "Missing entry for utt1 and utt3 " + str(scores_file)


@pytest.mark.parametrize("first,second", [("target", "nontarget"), ("nontarget", "target")])
def test_compute_eer_rejects_conflicting_trial_labels(tmp_path, first, second):
    trials = tmp_path / "trials"
    scores = tmp_path / "scores"
    trials.write_text(
        f"a b {first}\na c target\nb c nontarget\na b {second}\n", encoding="utf-8"
    )
    scores.write_text("a b 0.9\na c 0.8\nb c 0.2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Conflicting labels for trial a b"):
        _load_helper().compute_eer(trials, scores)


def test_compute_eer_allows_repeated_identical_trial_labels(tmp_path):
    trials = tmp_path / "trials"
    scores = tmp_path / "scores"
    trials.write_text("a b target\na b target\na c nontarget\n", encoding="utf-8")
    scores.write_text("a b 0.9\na c 0.1\n", encoding="utf-8")

    assert _load_helper().compute_eer(trials, scores)[0] == 0.0
