from itertools import cycle, islice

import torch
import numpy as np
import logging
import math
import random
import torch.distributed as dist
from torch.utils.data import DistributedSampler
from torch.utils.data import BatchSampler, Sampler
import torch.distributed as dist

from funasr.register import tables


@tables.register("batch_sampler_classes", "BatchSampler")
@tables.register("batch_sampler_classes", "CustomDistributedBatchSampler")
@tables.register("batch_sampler_classes", "CustomDistributedDynamicBatchSampler")
@tables.register("batch_sampler_classes", "DynamicBatchLocalShuffleSampler")
@tables.register("batch_sampler_classes", "RankFullLocalShuffleBatchSampler")
@tables.register("batch_sampler_classes", "RankFullLocalShuffleDynamicBatchSampler")
def CustomDistributedBatchSampler_fn(dataset, **kwargs):
    """Customdistributedbatchsampler fn.
    
        Args:
            dataset: TODO.
            **kwargs: Additional keyword arguments.
        """
    dataloader_args = {}
    batch_type = kwargs.get("batch_type", "example")
    if batch_type == "example":
        batch_sampler = CustomDistributedBatchSampler(dataset, **kwargs)

    else:
        if kwargs.get("sort_size", -1) > 0:
            batch_sampler = CustomDistributedBufferDynamicBatchSampler(dataset, **kwargs)
        else:
            batch_sampler = CustomDistributedDynamicBatchSampler(dataset, **kwargs)
        # batch_sampler = CustomDistributedDynamicBatchSampler(dataset, **kwargs)

    dataloader_args["batch_sampler"] = batch_sampler
    dataloader_args["num_workers"] = kwargs.get("num_workers", 4)
    dataloader_args["pin_memory"] = kwargs.get("pin_memory", True)
    num_workers = dataloader_args.get("num_workers", 4)
    if num_workers > 0:
        dataloader_args["persistent_workers"] = kwargs.get("persistent_workers", True)
        dataloader_args["prefetch_factor"] = kwargs.get("prefetch_factor", 2)

    return dataloader_args


class _FixedExampleSampler(Sampler):
    def __len__(self):
        return max(0, self.num_samples // self.batch_size - self.start_step)

    def _remaining_batches(self, batches):
        # Checkpoint offsets count local batches, after filtering, sharding and sorting.
        del batches[:self.start_step]
        return iter(batches)

    def _prepare_example_pool(self):
        # All ranks must pad or truncate the same eligible examples before sharding.
        self._eligible = None
        count = len(self.dataset)
        if self.max_token_length is not None:
            self._eligible = [
                i for i in range(count)
                if self.dataset.get_source_len(i) / self.length_scale_source <= self.max_token_length
            ]
            count = len(self._eligible)
        global_batch = self.batch_size * self.num_replicas
        batches = count // global_batch if self.drop_last else (count + global_batch - 1) // global_batch
        self.total_size = batches * global_batch
        self.num_samples = batches * self.batch_size

    def _rank_indices(self):
        count = len(self.dataset) if self._eligible is None else len(self._eligible)
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.epoch)
            indices = torch.randperm(count, generator=generator).tolist()
            if self._eligible is not None:
                indices = [self._eligible[i] for i in indices]
        else:
            indices = list(range(count)) if self._eligible is None else self._eligible.copy()

        padding = self.total_size - count
        if padding < 0:
            del indices[self.total_size:]
        elif padding > 0:
            repeats, remainder = divmod(padding, count)
            indices += indices * repeats + indices[:remainder]
        return indices[self.rank::self.num_replicas]

    def set_epoch(self, epoch):
        if self.max_token_length is not None and epoch != self.epoch:
            self._prepare_example_pool()
        self.epoch = epoch


class CustomDistributedBatchSampler(_FixedExampleSampler):
    def __init__(
        self,
        dataset,
        batch_size,
        num_replicas=None,
        rank=None,
        shuffle=True,
        drop_last=False,
        is_training: bool = True,
        **kwargs,
    ):

        """Initialize CustomDistributedBatchSampler.
        
            Args:
                dataset: TODO.
                batch_size: Number of samples per batch.
                num_replicas: TODO.
                rank: TODO.
                shuffle: TODO.
                drop_last: TODO.
                is_training: Boolean flag for training.
                **kwargs: Additional keyword arguments.
            """
        try:
            rank = dist.get_rank()
            num_replicas = dist.get_world_size()
        except:
            rank = 0
            num_replicas = 1
        self.rank = rank
        self.num_replicas = num_replicas
        self.dataset = dataset
        self.batch_size = batch_size
        self.start_step = max(0, kwargs.get("start_step", 0))
        self.is_training = is_training
        self.shuffle = shuffle and is_training
        self.drop_last = drop_last
        self.epoch = 0
        self.max_token_length = kwargs.get("max_token_length", None)
        self.length_scale_source = kwargs.get("length_scale_source", 1.0)
        self._prepare_example_pool()

    def __iter__(self):
        indices = self._rank_indices()

        # Now that we have only the indices for this replica, chunk them into batches
        batches = [
            indices[i : i + self.batch_size] for i in range(0, len(indices), self.batch_size)
        ]

        # Drop the last batch if it's not full and drop_last is True
        if self.drop_last and batches and len(batches[-1]) != self.batch_size:
            batches = batches[:-1]

        return self._remaining_batches(batches)


class CustomDistributedBufferBatchSampler(_FixedExampleSampler):
    def __init__(
        self,
        dataset,
        batch_size,
        num_replicas=None,
        rank=None,
        shuffle=True,
        drop_last=False,
        is_training: bool = True,
        sort_size: int = 1024,
        **kwargs,
    ):

        """Initialize CustomDistributedBufferBatchSampler.
        
            Args:
                dataset: TODO.
                batch_size: Number of samples per batch.
                num_replicas: TODO.
                rank: TODO.
                shuffle: TODO.
                drop_last: TODO.
                is_training: Boolean flag for training.
                sort_size: Size/dimension parameter.
                **kwargs: Additional keyword arguments.
            """
        try:
            rank = dist.get_rank()
            num_replicas = dist.get_world_size()
        except:
            rank = 0
            num_replicas = 1
        self.rank = rank
        self.num_replicas = num_replicas
        self.dataset = dataset
        self.batch_size = batch_size
        self.start_step = max(0, kwargs.get("start_step", 0))
        self.is_training = is_training
        self.shuffle = shuffle and is_training
        self.drop_last = drop_last
        self.epoch = 0
        self.max_token_length = kwargs.get("max_token_length", None)
        self.length_scale_source = kwargs.get("length_scale_source", 1.0)
        self._prepare_example_pool()
        self.sort_size = sort_size

    def __iter__(self):
        indices = self._rank_indices()

        # Sorting is local, but batch boundaries belong to the entire rank.
        # _rank_indices has already applied padding or drop_last.
        size = max(1, self.sort_size)
        for start in range(0, len(indices), size):
            indices[start : start + size] = sorted(
                indices[start : start + size], key=self.dataset.get_source_len
            )
        batches = self._create_batches_from_buffer(indices) if indices else []
        return self._remaining_batches(batches)

    def _create_batches_from_buffer(self, buffer):
        # Function to convert the sorted buffer into batches
        """Internal: create batches from buffer.
        
            Args:
                buffer: TODO.
            """
        batched_buffer = [
            buffer[i : i + self.batch_size] for i in range(0, len(buffer), self.batch_size)
        ]
        if self.drop_last and len(batched_buffer[-1]) != self.batch_size:
            batched_buffer = batched_buffer[:-1]
        return batched_buffer


class CustomDistributedDynamicBatchSampler(DistributedSampler):
    def __init__(
        self,
        dataset,
        batch_size,
        num_replicas=None,
        rank=None,
        shuffle=True,
        drop_last=False,
        is_training: bool = True,
        **kwargs,
    ):

        """Initialize CustomDistributedDynamicBatchSampler.
        
            Args:
                dataset: TODO.
                batch_size: Number of samples per batch.
                num_replicas: TODO.
                rank: TODO.
                shuffle: TODO.
                drop_last: TODO.
                is_training: Boolean flag for training.
                **kwargs: Additional keyword arguments.
            """
        try:
            rank = dist.get_rank()
            num_replicas = dist.get_world_size()
        except:
            rank = 0
            num_replicas = 1
        self.rank = rank
        self.num_replicas = num_replicas
        self.dataset = dataset
        self.batch_size = batch_size
        self.start_step = max(0, kwargs.get("start_step", 0))
        self.batch_num = 1
        self.is_training = is_training
        self.shuffle = shuffle and is_training
        self.drop_last = drop_last

        self.total_size = len(self.dataset)
        # self.num_samples = int(math.ceil(self.total_size / self.num_replicas))
        self.epoch = 0
        self.max_token_length = kwargs.get("max_token_length", 2048)
        self.length_scale_source = kwargs.get("length_scale_source", 1.0)

    def __iter__(self):
        """Internal: iter  ."""
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = range(len(self.dataset))

        if self.is_training and self.num_replicas > 1:
            # Sharding examples before packing can give ranks different numbers
            # of backward calls. Form one batch per rank from the same stream.
            packed = self._pack_batches(indices)
            first_step = list(islice(packed, self.num_replicas))
            step = first_step
            batches = []
            while step:
                if len(step) < self.num_replicas:
                    if self.drop_last:
                        break
                    # Repeat from the start, even if the entire epoch is shorter
                    # than one distributed step.
                    missing = self.num_replicas - len(step)
                    step = step + list(islice(cycle(first_step), missing))
                batches.append(step[self.rank])
                step = list(islice(packed, self.num_replicas))
        else:
            # Validation must not repeat examples to fill a distributed step.
            batches = list(
                self._pack_batches(indices[self.rank : self.total_size : self.num_replicas])
            )

        del batches[: self.start_step]
        self.batch_num = len(batches)
        return iter(batches)

    def _pack_batches(self, indices):
        batch = []
        max_len_in_batch = 0
        for idx in indices:
            sample_length = self.dataset.get_source_len(idx)
            if sample_length > self.max_token_length:
                continue
            padded_length = max(max_len_in_batch, sample_length) * (len(batch) + 1)
            if batch and padded_length > self.batch_size:
                yield batch
                batch = []
                max_len_in_batch = 0
            batch.append(idx)
            max_len_in_batch = max(max_len_in_batch, sample_length)

        if batch and (not self.drop_last or len(batch) * max_len_in_batch == self.batch_size):
            yield batch

    def __len__(self):

        """Internal: len  ."""
        return self.batch_num

    def set_epoch(self, epoch):
        """Set epoch.
        
            Args:
                epoch: TODO.
            """
        self.epoch = epoch


class CustomDistributedBufferDynamicBatchSampler(DistributedSampler):
    def __init__(
        self,
        dataset,
        batch_size,
        batch_type="token",
        num_replicas=None,
        rank=None,
        rank_split=False,
        shuffle=True,
        drop_last=False,
        is_training: bool = True,
        sort_size: int = 1024,
        start_step: int = 0,
        **kwargs,
    ):

        """Initialize CustomDistributedBufferDynamicBatchSampler.
        
            Args:
                dataset: TODO.
                batch_size: Number of samples per batch.
                batch_type: TODO.
                num_replicas: TODO.
                rank: TODO.
                rank_split: TODO.
                shuffle: TODO.
                drop_last: TODO.
                is_training: Boolean flag for training.
                sort_size: Size/dimension parameter.
                start_step: TODO.
                **kwargs: Additional keyword arguments.
            """
        try:
            rank = dist.get_rank()
            num_replicas = dist.get_world_size()
        except:
            rank = 0
            num_replicas = 1

        # if rank_split:
        #     logging.info(f"Warning, rank_split: {rank_split}, batch and shuffle data in local rank")
        #     rank = 0
        #     num_replicas = 1

        self.rank = rank
        self.num_replicas = num_replicas
        self.dataset = dataset
        self.batch_size = batch_size
        self.batch_type = batch_type
        self.is_training = is_training
        self.shuffle = shuffle and is_training
        self.drop_last = drop_last

        self.total_size = len(self.dataset)
        self.num_samples = int(math.ceil(self.total_size / self.num_replicas))
        self.epoch = 0
        self.sort_size = sort_size * num_replicas
        self.max_token_length = kwargs.get("max_token_length", 2048)
        self.length_scale_source = kwargs.get("length_scale_source", 1.0)
        self.batch_size_sample_max = kwargs.get("batch_size_sample_max", 200)
        self.start_step = start_step
        self.batch_num = 1
        if self.start_step > 0:
            logging.info(f"Warning, start_step > 0, dataloader start from step: {self.start_step}")
        # super().__init__(
        #     dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle, drop_last=drop_last
        # )

    def __iter__(self):
        """Internal: iter  ."""
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))

        # Create sorted buffers and form batches
        buffer_batches = []
        for i in range(0, len(indices), self.sort_size):
            buffer = sorted(
                indices[i : i + self.sort_size], key=lambda idx: self.dataset.get_source_len(idx)
            )
            batch = []
            max_len_in_batch = 0
            count = 1
            for idx in buffer:
                original_sample_length = self.dataset.get_source_len(idx)
                if original_sample_length > self.max_token_length:
                    continue
                sample_length = 1 if self.batch_type == "example" else original_sample_length
                potential_batch_length = max(max_len_in_batch, sample_length) * (len(batch) + 1)
                if potential_batch_length <= self.batch_size and count < self.batch_size_sample_max:
                    batch.append(idx)
                    max_len_in_batch = max(max_len_in_batch, sample_length)
                    count += 1
                else:
                    if batch:
                        buffer_batches.append(batch)
                    batch = [idx]
                    max_len_in_batch = sample_length
                    count = 1
            if batch:
                buffer_batches.append(batch)

        # A distributed step needs one packed batch per rank. Validation shares
        # the training config but still needs all ranks to reach the last step.
        remainder = len(buffer_batches) % self.num_replicas
        if remainder:
            missing = self.num_replicas - remainder
            if self.is_training and self.drop_last:
                del buffer_batches[-remainder:]
            elif self.shuffle:
                # Preserve epoch-seeded choices without reseeding Python's global RNG.
                buffer_batches += random.Random(self.epoch).choices(buffer_batches, k=missing)
            else:
                buffer_batches += list(islice(cycle(buffer_batches), missing))

        rank_batches = buffer_batches[self.rank :: self.num_replicas]
        final_batches = rank_batches[self.start_step :]
        self.batch_num = len(final_batches)

        logging.info(
            f"rank: {self.rank}, dataloader start from step: {self.start_step}, batch_num: {len(rank_batches)}, after: {self.batch_num}"
        )
        return iter(final_batches)

    def __len__(self):
        # Calculate the number of batches per epoch for the current rank
        """Internal: len  ."""
        return self.batch_num

    def set_epoch(self, epoch):
        """Set epoch.
        
            Args:
                epoch: TODO.
            """
        self.epoch = epoch


class DistributedSamplerWarp(BatchSampler):
    def __init__(
        self, dataset, batch_size, num_replicas=None, rank=None, shuffle=True, drop_last=False
    ):
        """Initialize DistributedSamplerWarp.
        
            Args:
                dataset: TODO.
                batch_size: Number of samples per batch.
                num_replicas: TODO.
                rank: TODO.
                shuffle: TODO.
                drop_last: TODO.
            """
        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = torch.distributed.get_rank()

        self.dataset = dataset
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.drop_last = drop_last

        # Create an instance of the DistributedSampler
        self.sampler = DistributedSampler(
            self.dataset, num_replicas=self.num_replicas, rank=self.rank, shuffle=self.shuffle
        )

        # Call BatchSampler's constructor
        super().__init__(self.sampler, batch_size, drop_last)

    def __iter__(self):
        # If we shuffle, we need to call the set_epoch method
        """Internal: iter  ."""
        if self.shuffle:
            self.sampler.set_epoch(self.epoch)

        # Generate batch indices using the parent class
        return super().__iter__()

    def set_epoch(self, epoch):
        """Set epoch.
        
            Args:
                epoch: TODO.
            """
        self.epoch = epoch
