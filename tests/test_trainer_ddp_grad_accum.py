"""Regression tests for gradient accumulation with local and distributed trainers."""

import os
import socket
import tempfile
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from funasr.train_utils.trainer import Trainer
from funasr.train_utils.trainer_ds import Trainer as TrainerDS


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 1, bias=False)
        torch.nn.init.ones_(self.linear.weight)

    def forward(self, x):
        loss = self.linear(x).pow(2).mean()
        return loss, {"loss": loss.detach()}, torch.tensor(1.0)


class _RankLoader:
    """Each rank sees different data, as with DistributedSampler."""

    def __init__(self, rank, num_batches):
        self.rank = rank
        self.num_batches = num_batches
        self.batch_sampler = self

    def set_epoch(self, epoch):
        pass

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for i in range(self.num_batches):
            yield {"x": torch.full((2, 4), float(self.rank * 10 + i + 1))}


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world_size, port, out_dir, accum_grad, num_batches):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        model = torch.nn.parallel.DistributedDataParallel(_TinyModel())
        optim = torch.optim.SGD(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1.0)
        trainer = Trainer(
            local_rank=rank,
            use_ddp=True,
            device="cpu",
            output_dir=out_dir,
            accum_grad=accum_grad,
            grad_clip=-1,
            log_interval=10**6,
            save_checkpoint_interval=10**6,
        )
        trainer.train_epoch(
            model=model,
            optim=optim,
            scheduler=scheduler,
            dataloader_train=_RankLoader(rank, num_batches),
            dataloader_val=_RankLoader(rank, 1),
            epoch=0,
        )
        torch.save(
            model.module.linear.weight.detach().clone(), os.path.join(out_dir, f"w{rank}.pt")
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo backend is required")
@pytest.mark.parametrize("accum_grad,num_batches", [(1, 2), (2, 4), (3, 6), (4, 3), (4, 6)])
def test_ddp_replicas_stay_identical_with_gradient_accumulation(accum_grad, num_batches):
    world_size = 2
    with tempfile.TemporaryDirectory() as out_dir:
        mp.spawn(
            _worker,
            args=(world_size, _free_port(), out_dir, accum_grad, num_batches),
            nprocs=world_size,
            join=True,
        )
        weights = [torch.load(os.path.join(out_dir, f"w{r}.pt")) for r in range(world_size)]
    # Every optimizer step must use the all-reduced gradient of the whole window,
    # so all replicas keep identical parameters.
    assert torch.allclose(weights[0], weights[1]), (weights[0], weights[1])

    # Replicas can agree even when every gradient has the wrong scale.
    # Compare against one optimizer consuming the combined batch at each step.
    reference = _TinyModel()
    optim = torch.optim.SGD(reference.parameters(), lr=1e-3)
    loaders = [_RankLoader(rank, num_batches) for rank in range(world_size)]
    steps = list(zip(*loaders))
    for start in range(0, num_batches, accum_grad):
        window = steps[start : start + accum_grad]
        x = torch.cat([batch["x"] for batches in window for batch in batches])
        loss, _, _ = reference(x)
        loss.backward()
        optim.step()
        optim.zero_grad()
    torch.testing.assert_close(weights[0], reference.linear.weight.detach())


def _uneven_token_step(rank, port, out_dir):
    from funasr.datasets.audio_datasets.samplers import CustomDistributedBatchSampler_fn

    class Dataset:
        def __len__(self):
            return 3

        def get_source_len(self, i):
            return [1, 2, 8][i]

        def __getitem__(self, i):
            return {"x": torch.full((4,), float(i + 1))}

    class WeightedModel(_TinyModel):
        def forward(self, x):
            loss, stats, _ = super().forward(x)
            return loss, stats, loss.new_tensor(x.size(0))

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        data = Dataset()
        options = CustomDistributedBatchSampler_fn(
            data,
            batch_type="token",
            batch_size=8,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )
        loader = torch.utils.data.DataLoader(data, **options)
        # Check before entering any training collectives, so a regression cannot hang.
        assert list(loader.batch_sampler) == ([[0, 1]] if rank == 0 else [[2]])

        reference = _TinyModel()
        optim = torch.optim.SGD(reference.parameters(), lr=1e-3)
        loss, _, _ = reference(torch.stack([data[i]["x"] for i in range(len(data))]))
        loss.backward()
        optim.step()

        for trainer_cls in (Trainer, TrainerDS):
            model = torch.nn.parallel.DistributedDataParallel(WeightedModel())
            optim = torch.optim.SGD(model.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1.0)
            trainer = trainer_cls(
                rank=rank,
                local_rank=rank,
                world_size=2,
                device="cpu",
                use_ddp=True,
                output_dir=out_dir,
                accum_grad=2,
                grad_clip=-1,
            )
            trainer.train_epoch(
                model=model,
                optim=optim,
                scheduler=scheduler,
                dataloader_train=loader,
                dataloader_val=loader,
                epoch=0,
            )
            assert scheduler.last_epoch == 1
            torch.testing.assert_close(model.module.linear.weight, reference.linear.weight)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo backend is required")
def test_ddp_token_step_matches_combined_batch(tmp_path):
    mp.spawn(_uneven_token_step, args=(_free_port(), str(tmp_path)), nprocs=2, join=True)


@pytest.mark.parametrize("trainer_cls", [Trainer, TrainerDS], ids=["trainer", "trainer_ds"])
def test_short_accumulation_window_uses_actual_batches(trainer_cls, tmp_path):
    class EstimatedLoader(_RankLoader):
        def __len__(self):
            return 8  # An estimate must not decide when to step.

    model = _TinyModel()
    optim = torch.optim.SGD(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1.0)
    trainer = trainer_cls(
        local_rank=0, device="cpu", output_dir=str(tmp_path), accum_grad=4, grad_clip=-1
    )
    trainer.train_epoch(
        model=model,
        optim=optim,
        scheduler=scheduler,
        epoch=0,
        dataloader_train=EstimatedLoader(0, 6),
        dataloader_val=_RankLoader(0, 1),
    )
    assert scheduler.last_epoch == 2
    # Each of the four weights sees gradient 8 * weight * mean(x**2).
    expected = (1 - 0.008 * 7.5) * (1 - 0.008 * 30.5)
    torch.testing.assert_close(model.linear.weight, torch.full_like(model.linear.weight, expected))


@pytest.mark.parametrize("trainer_cls", [Trainer, TrainerDS], ids=["trainer", "trainer_ds"])
def test_unscaled_loss_in_partial_window(trainer_cls, tmp_path):
    class UnsizedLoader(_RankLoader):
        __len__ = None

    model = _TinyModel()
    optim = torch.optim.SGD(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1.0)
    trainer = trainer_cls(
        local_rank=0, device="cpu", output_dir=str(tmp_path), accum_grad=4, log_interval=1
    )
    trainer.train_epoch(
        model=model,
        optim=optim,
        scheduler=scheduler,
        epoch=0,
        dataloader_train=UnsizedLoader(1, 2),
        dataloader_val=_RankLoader(0, 1),
    )
    # Losses are (4 * 11)**2 and (4 * 12)**2. Logging their mean must
    # neither divide by the accumulation size nor overflow on exp(mean).
    assert trainer.train_loss_avg == pytest.approx(2120.0)
    assert scheduler.last_epoch == 1
