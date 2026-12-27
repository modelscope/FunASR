"""Regression tests: grad clipping with a GradScaler must act on unscaled gradients."""

import pytest
import torch

from funasr.train_utils.trainer import Trainer as Trainer
from funasr.train_utils.trainer_ds import Trainer as TrainerDS


class _LinearLoss(torch.nn.Module):
    def __init__(self, grad):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(4))
        self.grad = grad

    def forward(self, x):
        # d(loss)/d(weight) == self.grad for every element
        loss = (self.weight * self.grad).sum() * x.mean()
        return loss, {"loss": loss.detach()}, torch.tensor(1.0)


class _Loader:
    def __init__(self, num_batches):
        self.num_batches = num_batches
        self.batch_sampler = self

    def set_epoch(self, epoch):
        pass

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            yield {"x": torch.ones(1)}


def _run(trainer_cls, tmp_path, grad, num_batches, init_scale, grad_clip=1.0, growth_interval=10**6):
    model = _LinearLoss(grad)
    optim = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=1, gamma=0.5)
    scaler = torch.amp.GradScaler("cpu", init_scale=init_scale, growth_interval=growth_interval)
    conf = dict(
        local_rank=0,
        use_fp16=True,
        device="cpu",
        output_dir=str(tmp_path),
        accum_grad=1,
        grad_clip=grad_clip,
        log_interval=10**6,
        save_checkpoint_interval=10**6,
    )
    trainer = trainer_cls(**conf)
    if trainer_cls is Trainer:
        trainer.train_epoch(
            model=model,
            optim=optim,
            scheduler=scheduler,
            scaler=scaler,
            dataloader_train=_Loader(num_batches),
            dataloader_val=_Loader(1),
            epoch=0,
        )
    else:
        for batch_idx, batch in enumerate(_Loader(num_batches)):
            loss_dict = {"batch_idx": batch_idx}
            trainer.forward_step(model, batch, loss_dict=loss_dict)
            trainer.backward_step(model, scaler, loss_dict=loss_dict)
            trainer.update_step(model, optim, scheduler, scaler, loss_dict=loss_dict)
    return model, scaler, scheduler


@pytest.mark.parametrize("trainer_cls", [Trainer, TrainerDS], ids=["trainer", "trainer_ds"])
def test_grad_clip_uses_unscaled_gradients(trainer_cls, tmp_path):
    # True gradient norm is 200, so one SGD step with lr=1 must move the
    # weights by exactly grad_clip=1.0, independent of the loss scale.
    model, _, _ = _run(trainer_cls, tmp_path, grad=100.0, num_batches=1, init_scale=2.0**16)
    assert torch.linalg.vector_norm(model.weight.detach()).item() == pytest.approx(1.0, rel=1e-4)


@pytest.mark.parametrize("trainer_cls", [Trainer, TrainerDS], ids=["trainer", "trainer_ds"])
def test_overflowing_step_backs_off_loss_scale(trainer_cls, tmp_path):
    # The scaled gradient overflows to inf. The step must be skipped and the
    # scaler must lower its scale; otherwise every later step overflows too.
    init_scale = 2.0**16
    model, scaler, _ = _run(trainer_cls, tmp_path, grad=1e35, num_batches=3, init_scale=init_scale)
    assert scaler.get_scale() < init_scale
    assert torch.count_nonzero(model.weight.detach()) == 0


@pytest.mark.parametrize("trainer_cls", [Trainer, TrainerDS], ids=["trainer", "trainer_ds"])
def test_overflow_without_clipping_preserves_the_first_learning_rate(trainer_cls, tmp_path):
    # 1e34 * 65536 overflows float32. At half the scale the next update is finite.
    model, scaler, scheduler = _run(
        trainer_cls, tmp_path, grad=1e34, num_batches=2, init_scale=2.0**16, grad_clip=0
    )

    assert scaler.get_scale() == 2.0**15
    assert scheduler.last_epoch == 1
    assert scheduler.get_last_lr() == [0.5]
    # The single optimizer step should have used the initial lr of 1.0.
    torch.testing.assert_close(model.weight, torch.full_like(model.weight, -1e34))


@pytest.mark.parametrize("trainer_cls", [Trainer, TrainerDS], ids=["trainer", "trainer_ds"])
def test_growing_scale_still_advances_scheduler(trainer_cls, tmp_path):
    model, scaler, scheduler = _run(
        trainer_cls, tmp_path, grad=1.0, num_batches=2, init_scale=32, grad_clip=0, growth_interval=1
    )
    assert scaler.get_scale() == 128
    assert scheduler.last_epoch == 2
    torch.testing.assert_close(model.weight, torch.full_like(model.weight, -1.5))
