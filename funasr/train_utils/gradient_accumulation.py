from collections import deque
from itertools import islice

import torch.distributed as dist


def accumulation_batches(dataloader, accum_grad):
    """Yield each batch with its actual window size and optimizer-step flag."""
    if accum_grad == 1:
        for batch in dataloader:
            yield batch, 1, True
        return
    if accum_grad < 1:
        raise ValueError("accum_grad must be positive")

    # A dynamic loader's length can be an estimate. Count the batches it
    # actually yields before scaling any loss in the final window.
    batches = iter(dataloader)
    while True:
        window = deque(islice(batches, accum_grad))
        if not window:
            return
        size = len(window)
        while window:
            batch = window.popleft()
            yield batch, size, not window


def check_epoch_progress(trainer, epoch, start_step, writer):
    """Reject a full pass with no training data before validation or checkpointing."""
    # A split can be empty, and a resumed epoch can already be at its end.
    # Older checkpoints may only have a split index or a split-local offset.
    if trainer.step_in_epoch or start_step or trainer.start_data_split_i:
        return
    trainer.close(writer=writer)
    raise ValueError(
        f"Epoch {epoch + 1} produced no training batches. Check the training data, "
        "length filters, batch size, world size and drop_last."
    )


def interval_due(step, interval, window_size, should_step):
    """Run periodic validation or saving once at the end of the window."""
    # Checkpoints don't store pending gradients. The last scheduled step
    # belongs to this window if it falls in (step - window_size, step].
    return should_step and step % abs(interval) < window_size


def distributed_loss(loss, weight, world_size):
    """Scale the local contribution to the weighted mean across workers."""
    # all_reduce writes in place. Backward may still need the original weight
    # when its dtype matches the loss and the cast below shares its storage.
    total_weight = weight.detach().sum()
    dist.all_reduce(total_weight, op=dist.ReduceOp.SUM)
    local_sum = (loss * weight.to(loss.dtype)).sum()
    # DistributedDataParallel averages the gradients across workers.
    return local_sum / total_weight * world_size
