from collections import deque
from itertools import islice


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
