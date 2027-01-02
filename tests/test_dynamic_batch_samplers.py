"""Regression tests for the dynamic token batch samplers."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(monkeypatch, name, path):
    # Load the module from its file so the test does not need FunASR's
    # optional audio and model dependencies.
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


class FakeDataset:
    def __len__(self):
        return 2

    def get_source_len(self, idx):
        return 1000


# sort_size <= 0 uses CustomDistributedDynamicBatchSampler,
# sort_size > 0 uses CustomDistributedBufferDynamicBatchSampler.
@pytest.mark.parametrize("sort_size", [-1, 2])
def test_long_samples_do_not_create_empty_batches(monkeypatch, sort_size):
    _load(monkeypatch, "funasr.register", "funasr/register.py")
    samplers = _load(
        monkeypatch, "samplers_under_test", "funasr/datasets/audio_datasets/samplers.py"
    )

    # Each sample (1000 tokens) is longer than batch_size but still within
    # max_token_length, so each one should get its own batch.
    batch_sampler = samplers.CustomDistributedBatchSampler_fn(
        FakeDataset(),
        batch_type="token",
        batch_size=900,
        max_token_length=1024,
        num_replicas=1,
        rank=0,
        shuffle=False,
        sort_size=sort_size,
    )["batch_sampler"]

    assert list(batch_sampler) == [[0], [1]]


@pytest.mark.parametrize("batch_type", ["token", "length"])
def test_espnet_style_sampler_long_samples_do_not_create_empty_batches(
    monkeypatch, batch_type
):
    _load(monkeypatch, "funasr.register", "funasr/register.py")
    espnet_samplers = _load(
        monkeypatch,
        "espnet_samplers_under_test",
        "funasr/datasets/audio_datasets/espnet_samplers.py",
    )

    class LongDataset:
        def __len__(self):
            return 2

        def get_source_len(self, idx):
            return 1000

        def get_target_len(self, idx):
            return 50

    batch_sampler = espnet_samplers.EspnetStyleBatchSampler_fn(
        LongDataset(),
        batch_type=batch_type,
        batch_size=900,
        shuffle=False,
    )["batch_sampler"]

    batches = list(batch_sampler)
    assert batches == [[0], [1]]
    assert len(batch_sampler) == 2


def test_espnet_style_sampler_keeps_normal_and_mixed_batches(monkeypatch):
    _load(monkeypatch, "funasr.register", "funasr/register.py")
    espnet_samplers = _load(
        monkeypatch,
        "espnet_samplers_under_test",
        "funasr/datasets/audio_datasets/espnet_samplers.py",
    )

    class MixedDataset:
        lengths = [300, 400, 500, 1000]

        def __len__(self):
            return len(self.lengths)

        def get_source_len(self, idx):
            return self.lengths[idx]

        def get_target_len(self, idx):
            return 0

    batch_sampler = espnet_samplers.EspnetStyleBatchSampler_fn(
        MixedDataset(),
        batch_type="token",
        batch_size=900,
        shuffle=False,
    )["batch_sampler"]

    batches = list(batch_sampler)
    assert batches == [[0, 1], [2], [3]]
    assert len(batch_sampler) == 3


@pytest.mark.parametrize(
    "lengths, world, drop_last, expected",
    [
        # A rank-first split would produce four batches on rank 0 and one on rank 1.
        ([8, 1] * 4, 2, False, [[[0], [2], [4], [6]], [[1], [3], [5], [7]]]),
        ([8, 1, 8, 1, 8], 2, True, [[[0], [2]], [[1], [3]]]),
        ([8, 1, 8, 1, 8], 2, False, [[[0], [2], [4]], [[1], [3], [0]]]),
        ([9, 1, 9, 2, 9, 1], 2, False, [[[1, 3, 5]], [[1, 3, 5]]]),
        ([8], 3, False, [[[0]], [[0]], [[0]]]),
        ([8], 3, True, [[], [], []]),
        ([9, 9], 2, False, [[], []]),
    ],
)
def test_unsorted_token_batches_keep_ranks_in_step(
    monkeypatch, lengths, world, drop_last, expected
):
    _load(monkeypatch, "funasr.register", "funasr/register.py")
    samplers = _load(
        monkeypatch, "samplers_under_test", "funasr/datasets/audio_datasets/samplers.py"
    )
    monkeypatch.setattr(samplers.dist, "get_world_size", lambda: world)

    class Dataset:
        def __len__(self):
            return len(lengths)

        def get_source_len(self, idx):
            return lengths[idx]

    for rank, batches in enumerate(expected):
        monkeypatch.setattr(samplers.dist, "get_rank", lambda rank=rank: rank)
        for start_step in (0, 1, len(batches)):
            sampler = samplers.CustomDistributedBatchSampler_fn(
                Dataset(),
                batch_type="token",
                batch_size=8,
                max_token_length=8,
                sort_size=-1,
                shuffle=False,
                drop_last=drop_last,
                start_step=start_step,
            )["batch_sampler"]
            assert list(sampler) == batches[start_step:]
            assert len(sampler) == len(batches[start_step:])

        # Evaluation still visits each eligible example on just its original rank.
        validation = samplers.CustomDistributedBatchSampler_fn(
            Dataset(),
            batch_type="token",
            batch_size=8,
            max_token_length=8,
            is_training=False,
            shuffle=False,
        )["batch_sampler"]
        assert [i for batch in validation for i in batch] == [
            i for i in range(rank, len(lengths), world) if lengths[i] <= 8
        ]


@pytest.mark.parametrize(
    "lengths, world, training, drop_last, expected",
    [
        # Three packed batches after filtering. Only the last distributed step is short.
        ([1, 2, 8, 8, 9], 2, True, True, [[[0, 1]], [[2]]]),
        ([1, 2, 8, 8, 9], 2, True, False, [[[0, 1], [3]], [[2], [0, 1]]]),
        ([1, 2, 8], 2, True, True, [[[0, 1]], [[2]]]),
        ([8], 3, True, True, [[], [], []]),
        ([8], 3, True, False, [[[0]], [[0]], [[0]]]),
        ([8], 3, False, True, [[[0]], [[0]], [[0]]]),
        ([9], 2, True, False, [[], []]),
    ],
)
def test_sorted_token_distributed_tail(monkeypatch, lengths, world, training, drop_last, expected):
    _load(monkeypatch, "funasr.register", "funasr/register.py")
    samplers = _load(
        monkeypatch, "samplers_under_test", "funasr/datasets/audio_datasets/samplers.py"
    )
    monkeypatch.setattr(samplers.dist, "get_world_size", lambda: world)

    class Dataset:
        def __len__(self):
            return len(lengths)

        def get_source_len(self, idx):
            return lengths[idx]

    for rank, batches in enumerate(expected):
        monkeypatch.setattr(samplers.dist, "get_rank", lambda: rank)
        for start_step in (0, 1):
            sampler = samplers.CustomDistributedBatchSampler_fn(
                Dataset(),
                batch_type="token",
                batch_size=8,
                sort_size=2,
                max_token_length=8,
                is_training=training,
                drop_last=drop_last,
                shuffle=False,
                start_step=start_step,
            )["batch_sampler"]
            state = random.getstate()
            assert list(sampler) == batches[start_step:]
            assert len(sampler) == len(batches[start_step:])
            assert random.getstate() == state


@pytest.mark.parametrize("drop_last", [False, True])
def test_sorted_token_sample_limit_includes_first_batch(monkeypatch, drop_last):
    _load(monkeypatch, "funasr.register", "funasr/register.py")
    samplers = _load(
        monkeypatch, "samplers_under_test", "funasr/datasets/audio_datasets/samplers.py"
    )
    monkeypatch.setattr(samplers.dist, "get_world_size", lambda: 2)

    class Dataset:
        def __len__(self):
            return 6

        def get_source_len(self, idx):
            return 2

    # Six samples fit exactly one distributed step. A 2/3/1 split would
    # either discard the last sample or pad a second step with duplicates.
    for rank, expected in enumerate([[[0, 1, 2]], [[3, 4, 5]]]):
        monkeypatch.setattr(samplers.dist, "get_rank", lambda rank=rank: rank)
        sampler = samplers.CustomDistributedBatchSampler_fn(
            Dataset(),
            batch_type="token",
            batch_size=8,
            batch_size_sample_max=3,
            sort_size=3,
            shuffle=False,
            drop_last=drop_last,
        )["batch_sampler"]
        assert list(sampler) == expected


@pytest.mark.parametrize("kind", ["example", "buffered_example", "token", "sorted_token"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("drop_last", [True, False])
def test_resume_skips_completed_local_batches(monkeypatch, kind, rank, drop_last):
    _load(monkeypatch, "funasr.register", "funasr/register.py")
    samplers = _load(
        monkeypatch, "samplers_under_test", "funasr/datasets/audio_datasets/samplers.py"
    )
    monkeypatch.setattr(samplers.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(samplers.dist, "get_world_size", lambda: 2)

    class Dataset:
        def __len__(self):
            return 61

        def get_source_len(self, idx):
            return 1 + idx % 7

    def batches(start_step, training=True):
        options = dict(
            batch_size=3, max_token_length=6, shuffle=True, drop_last=drop_last,
            is_training=training, start_step=start_step,
        )
        if kind == "buffered_example":
            sampler = samplers.CustomDistributedBufferBatchSampler(Dataset(), sort_size=5, **options)
        else:
            if kind in ("token", "sorted_token"):
                options.update(batch_type="token", batch_size=10,
                               sort_size=5 if kind == "sorted_token" else -1)
            sampler = samplers.CustomDistributedBatchSampler_fn(Dataset(), **options)["batch_sampler"]
        sampler.set_epoch(17)
        state = random.getstate()
        result = list(sampler)
        assert random.getstate() == state
        assert len(sampler) == len(result)
        return result

    full = batches(0)
    assert len(full) > 4
    for step in (1, 4, len(full), len(full) + 1):
        assert batches(step) == full[step:]
    # Validation is built separately without the training checkpoint offset.
    assert batches(0, training=False)
