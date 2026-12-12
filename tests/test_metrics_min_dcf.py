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
