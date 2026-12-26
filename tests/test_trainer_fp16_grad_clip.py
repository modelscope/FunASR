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


def _scaler(init_scale):
    return torch.amp.GradScaler("cpu", init_scale=init_scale, growth_interval=10**6)


def _run(trainer_cls, tmp_path, grad, num_batches, init_scale):
    model = _LinearLoss(grad)
    optim = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1.0)
    scaler = _scaler(init_scale)
    conf = dict(
        local_rank=0,
        use_fp16=True,
        device="cpu",
        output_dir=str(tmp_path),
        accum_grad=1,
        grad_clip=1.0,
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
    return model, scaler


@pytest.mark.parametrize("trainer_cls", [Trainer, TrainerDS], ids=["trainer", "trainer_ds"])
def test_grad_clip_uses_unscaled_gradients(trainer_cls, tmp_path):
    # True gradient norm is 200, so one SGD step with lr=1 must move the
    # weights by exactly grad_clip=1.0, independent of the loss scale.
    model, _ = _run(trainer_cls, tmp_path, grad=100.0, num_batches=1, init_scale=2.0**16)
    assert torch.linalg.vector_norm(model.weight.detach()).item() == pytest.approx(1.0, rel=1e-4)


@pytest.mark.parametrize("trainer_cls", [Trainer, TrainerDS], ids=["trainer", "trainer_ds"])
def test_overflowing_step_backs_off_loss_scale(trainer_cls, tmp_path):
    # The scaled gradient overflows to inf. The step must be skipped and the
    # scaler must lower its scale; otherwise every later step overflows too.
    init_scale = 2.0**16
    model, scaler = _run(trainer_cls, tmp_path, grad=1e35, num_batches=3, init_scale=init_scale)
    assert scaler.get_scale() < init_scale
    assert torch.count_nonzero(model.weight.detach()) == 0
