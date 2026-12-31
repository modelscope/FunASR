import importlib.util
from pathlib import Path

import pytest
import torch


def _load_metrics():
    path = Path(__file__).resolve().parents[1] / "funasr/metrics/compute_acc.py"
    spec = importlib.util.spec_from_file_location("metrics_compute_acc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("targets", [[[-1, -1]], [[], []]])
def test_accuracy_without_supervised_tokens(targets):
    metrics = _load_metrics()
    labels = torch.tensor(targets, dtype=torch.long)
    logits = torch.zeros(labels.numel(), 3)

    value = metrics.th_accuracy(logits, labels, -1)
    assert isinstance(value, float)
    assert value == 0.0

    score = metrics.compute_accuracy(torch.zeros_like(labels), labels, -1)
    assert score.shape == ()
    assert score.item() == 0.0


def test_mixed_batch_only_counts_supervised_tokens():
    metrics = _load_metrics()
    labels = torch.tensor([[-1, -1], [0, 1]])
    predictions = torch.tensor([[1, 1], [0, 0]])
    logits = torch.nn.functional.one_hot(predictions.flatten(), 2).float()

    assert metrics.th_accuracy(logits, labels, -1) == 0.5
    assert metrics.compute_accuracy(predictions, labels, -1).item() == 0.5


@pytest.mark.skipif(not hasattr(torch, "vmap"), reason="requires torch.vmap")
def test_per_utterance_accuracy_with_different_padding():
    metrics = _load_metrics()
    labels = torch.tensor([[1, -1, -1], [2, 1, 0], [-1, -1, -1]])
    predictions = torch.tensor([[1, -1, -1], [2, 0, 0], [-1, -1, -1]])

    def score(pred, target):
        return metrics.compute_accuracy(pred.unsqueeze(0), target.unsqueeze(0), -1)

    scores = torch.vmap(score)(predictions, labels)
    torch.testing.assert_close(scores, torch.tensor([1.0, 2 / 3, 0.0]))
