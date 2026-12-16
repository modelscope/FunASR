"""CustomLambdaLR works with torch versions whose LRScheduler has no verbose arg."""

import pytest
import torch

from funasr.schedulers.lambdalr_cus import CustomLambdaLR


def _optimizer(lr=1.0):
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr)


def test_custom_lambdalr_can_be_built_with_scheduler_conf():
    scheduler = CustomLambdaLR(_optimizer(), warmup_steps=10, total_steps=110)

    assert scheduler.get_last_lr() == pytest.approx([0.1])


def test_custom_lambdalr_warmup_then_linear_decay():
    optimizer = _optimizer()
    scheduler = CustomLambdaLR(optimizer, warmup_steps=4, total_steps=8)

    lrs = []
    for _ in range(8):
        lrs.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()

    assert lrs == pytest.approx([0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0])
