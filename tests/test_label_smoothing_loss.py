import pytest
import torch

from funasr.losses.label_smoothing_loss import LabelSmoothingLoss


@pytest.mark.parametrize("width", [0, 3])
def test_length_normalized_loss_without_valid_targets(width):
    criterion = LabelSmoothingLoss(4, -1, 0.0, normalize_length=True)
    logits = torch.randn(2, width, 4, requires_grad=True)
    targets = torch.full((2, width), -1, dtype=torch.long)

    loss = criterion(logits, targets)

    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_empty_utterance_does_not_dilute_valid_tokens():
    criterion = LabelSmoothingLoss(4, -1, 0.1, normalize_length=True)
    logits = torch.randn(2, 3, 4, requires_grad=True)
    targets = torch.tensor([[-1, -1, -1], [2, 0, -1]])
    actual = criterion(logits, targets)
    expected = criterion(logits[1:, :2], targets[1:, :2])

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0]
    )
