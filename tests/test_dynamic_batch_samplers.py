"""Regression tests for the dynamic token batch samplers."""

import importlib.util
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
        result = list(sampler)
        assert len(sampler) == len(result)
        return result

    full = batches(0)
    assert len(full) > 4
    for step in (1, 4, len(full), len(full) + 1):
        assert batches(step) == full[step:]
    # Validation is built separately without the training checkpoint offset.
    assert batches(0, training=False)
