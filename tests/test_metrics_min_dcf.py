import importlib.util
from pathlib import Path

import pytest


def _load_helper():
    path = Path(__file__).resolve().parent.parent / "funasr/metrics/compute_min_dcf.py"
    spec = importlib.util.spec_from_file_location("metrics_min_dcf", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_min_dcf_cannot_separate_identical_scores(tmp_path, order):
    trials = tmp_path / "trials"
    scores = tmp_path / "scores"
    trials.write_text("a b nontarget\na c target\n", encoding="utf-8")
    rows = ["a b 0.5\n", "a c 0.5\n"]
    scores.write_text("".join(rows[i] for i in order), encoding="utf-8")

    assert _load_helper().compute_min_dcf(str(scores), str(trials)) == (1.0, 0.5)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_min_dcf_rejects_nonfinite_scores(tmp_path, value):
    trials = tmp_path / "trials"
    scores = tmp_path / "scores"
    trials.write_text("a b target\na c nontarget\n", encoding="utf-8")
    scores.write_text(f"a c 0.2\na b {value}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="finite"):
        _load_helper().compute_min_dcf(scores, trials)


@pytest.mark.parametrize("p_target,c_miss,c_fa", [(0.8, 1, 1), (0.1, 20, 1)])
def test_min_dcf_can_accept_all_trials(p_target, c_miss, c_fa):
    metrics = _load_helper()
    scores = [0.1, 0.9]
    rates = metrics.ComputeErrorRates(scores, [1, 0])
    cost, threshold = metrics.ComputeMinDcf(*rates, p_target, c_miss, c_fa)

    assert cost == pytest.approx(1.0)
    assert threshold < min(scores)


def test_min_dcf_keeps_observed_threshold_on_equal_cost():
    metrics = _load_helper()
    rates = metrics.ComputeErrorRates([0.5, 0.5], [1, 0])
    assert metrics.ComputeMinDcf(*rates, 0.5, 1, 1) == (1.0, 0.5)


def test_error_rates_at_tied_thresholds_match_direct_decisions():
    scores = [0.7, 0.3, 0.9, 0.7, 0.7, 0.1]
    labels = [0, 1, 1, 0, 1, 0]
    fnrs, fprs, thresholds = _load_helper().ComputeErrorRates(scores, labels)

    assert thresholds == tuple(sorted(scores))
    for i, threshold in enumerate(thresholds):
        misses = sum(s <= threshold for s, y in zip(scores, labels) if y)
        false_alarms = sum(s > threshold for s, y in zip(scores, labels) if not y)
        assert fnrs[i] == pytest.approx(misses / 3)
        assert fprs[i] == pytest.approx(false_alarms / 3)


@pytest.mark.parametrize("first,second", [("target", "nontarget"), ("nontarget", "target")])
def test_compute_min_dcf_rejects_conflicting_trial_labels(tmp_path, first, second):
    trials = tmp_path / "trials"
    scores = tmp_path / "scores"
    trials.write_text(
        f"a b {first}\na c target\nb c nontarget\na b {second}\n", encoding="utf-8"
    )
    scores.write_text("a b 0.9\na c 0.8\nb c 0.2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Conflicting labels for trial a b"):
        _load_helper().compute_min_dcf(scores, trials)


def test_compute_min_dcf_allows_repeated_identical_trial_labels(tmp_path):
    trials = tmp_path / "trials"
    scores = tmp_path / "scores"
    trials.write_text("a b target\na b target\na c nontarget\n", encoding="utf-8")
    scores.write_text("a b 0.9\na c 0.1\n", encoding="utf-8")

    assert _load_helper().compute_min_dcf(scores, trials)[0] == 0.0
