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
