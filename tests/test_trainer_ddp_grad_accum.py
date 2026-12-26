"""Two-rank DDP regression test for gradient accumulation in funasr.train_utils.trainer."""

import os
import socket
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from funasr.train_utils.trainer import Trainer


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
@pytest.mark.parametrize("accum_grad,num_batches", [(1, 2), (2, 4), (3, 6)])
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
    for step, batches in enumerate(zip(*loaders), start=1):
        loss, _, _ = reference(torch.cat([batch["x"] for batch in batches]))
        (loss / accum_grad).backward()
        if step % accum_grad == 0:
            optim.step()
            optim.zero_grad()
    torch.testing.assert_close(weights[0], reference.linear.weight.detach())
