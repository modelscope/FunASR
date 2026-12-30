"""compute_audio_cmvn writes am.mvn next to cmvn_file, without model weights."""

import io
import json
import os

import pytest
import torch

from funasr.bin import compute_audio_cmvn
from funasr.frontends.wav_frontend import apply_cmvn, load_cmvn
from funasr.register import tables


class _FbankDataset(torch.utils.data.Dataset):
    def __init__(self, *args, **kwargs):
        self.feats = [torch.tensor([[1.0, 2.0], [3.0, 6.0]]), torch.tensor([[5.0, 10.0]])]

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, index):
        return self.feats[index]

    def collator(self, samples):
        return {"speech": torch.stack(samples)}


class _BatchSampler(dict):
    def __init__(self, dataset, is_training=False, **kwargs):
        super().__init__(batch_size=1)


@pytest.mark.parametrize(
    "features, error",
    [
        ([], "no feature frames"),
        ([torch.empty(0, 2)], "no feature frames"),
        ([torch.ones(1, 2), torch.tensor([[float("nan"), 1.0]])], "Non-finite CMVN features in batch 2"),
        ([torch.tensor([[1.0, float("inf")]])], "Non-finite CMVN features in batch 1"),
    ],
)
def test_invalid_features_preserve_existing_outputs(tmp_path, monkeypatch, features, error):
    class EmptyDataset(_FbankDataset):
        def __init__(self, *args, **kwargs):
            self.feats = features

    monkeypatch.setitem(tables.dataset_classes, "EmptyDataset", EmptyDataset)
    monkeypatch.setitem(tables.batch_sampler_classes, "CmvnTestSampler", _BatchSampler)
    output = tmp_path / "cmvn.json"
    transform = tmp_path / "am.mvn"
    output.write_text("previous statistics")
    transform.write_text("previous transform")

    with pytest.raises(ValueError, match=error):
        compute_audio_cmvn.main(
            dataset="EmptyDataset",
            dataset_conf={"batch_sampler": "CmvnTestSampler"},
            train_data_set_list="unused.jsonl",
            cmvn_file=str(output),
        )
    assert output.read_text() == "previous statistics"
    assert transform.read_text() == "previous transform"


def test_near_constant_features_keep_their_variance(tmp_path, monkeypatch):
    class NearConstantDataset(_FbankDataset):
        def __init__(self, *args, **kwargs):
            self.feats = [torch.tensor([[20.0 - 1 / 1024]]), torch.tensor([[20.0 + 1 / 1024]])]

    monkeypatch.setitem(tables.dataset_classes, "NearConstantDataset", NearConstantDataset)
    monkeypatch.setitem(tables.batch_sampler_classes, "CmvnTestSampler", _BatchSampler)
    output = tmp_path / "cmvn.json"
    compute_audio_cmvn.main(
        dataset="NearConstantDataset",
        dataset_conf={"batch_sampler": "CmvnTestSampler"},
        train_data_set_list="unused.jsonl",
        cmvn_file=str(output),
    )

    stats = json.loads(output.read_text())
    assert stats["var_stats"] == [800.0 + 2 / 1024**2]
    torch.testing.assert_close(
        load_cmvn(str(output.with_name("am.mvn"))), torch.tensor([[-20.0], [1024.0]])
    )


@pytest.mark.parametrize("split", [1, 3072, 4096])
def test_constant_and_rare_features_survive_cmvn_round_trip(tmp_path, monkeypatch, split):
    # One float32 ULP of variation in the last frame. Even in float64,
    # E[x**2] - E[x]**2 can lose the variance of this column.
    features = torch.full((4096, 3), 20.0)
    features[-1, 1] = torch.nextafter(torch.tensor(20.0), torch.tensor(21.0))
    features[:, 2] = torch.arange(4096) % 5

    class Dataset(_FbankDataset):
        def __init__(self, *args, **kwargs):
            self.feats = [features[:split], features[:0], features[split:]]

    monkeypatch.setitem(tables.dataset_classes, "CmvnTestDataset", Dataset)
    monkeypatch.setitem(tables.batch_sampler_classes, "CmvnTestSampler", _BatchSampler)
    output = tmp_path / "cmvn.json"
    compute_audio_cmvn.main(
        dataset="CmvnTestDataset",
        dataset_conf={"batch_sampler": "CmvnTestSampler"},
        train_data_set_list="unused.jsonl",
        cmvn_file=str(output),
    )
    stats = json.loads(output.read_text())
    assert stats["total_frames"] == len(features)
    assert stats["mean_stats"] == features.double().sum(0).tolist()
    cmvn = load_cmvn(str(tmp_path / "am.mvn"))
    variance = features.double().var(dim=0, unbiased=False)
    torch.testing.assert_close(cmvn[1], variance.clamp_min(1e-20).rsqrt().float())
    normalized = apply_cmvn(features.clone(), cmvn)
    assert torch.isfinite(normalized).all()
    assert not normalized[:, 0].any()
    torch.testing.assert_close(normalized[:, 1:].var(dim=0, unbiased=False), torch.ones(2))


def test_am_mvn_is_written_next_to_a_cmvn_file_without_directory(tmp_path, monkeypatch):
    monkeypatch.setitem(tables.dataset_classes, "CmvnTestDataset", _FbankDataset)
    monkeypatch.setitem(tables.batch_sampler_classes, "CmvnTestSampler", _BatchSampler)
    monkeypatch.chdir(tmp_path)

    opened = []
    real_open = open

    def recording_open(path, *args, **kwargs):
        opened.append(path)
        # Keep a regression from touching the filesystem root.
        if os.path.isabs(path) or path.startswith(("/", "\\")):
            return io.StringIO()
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(compute_audio_cmvn, "open", recording_open, raising=False)

    compute_audio_cmvn.main(
        dataset="CmvnTestDataset",
        dataset_conf={"batch_sampler": "CmvnTestSampler"},
        train_data_set_list="unused.jsonl",
        cmvn_file="cmvn.json",
    )

    assert opened == ["cmvn.json", "am.mvn"]
    cmvn = load_cmvn(str(tmp_path / "am.mvn"))
    # mean = [3, 6], variance = [8/3, 32/3]
    torch.testing.assert_close(cmvn[0], torch.tensor([-3.0, -6.0]))
    torch.testing.assert_close(cmvn[1], torch.tensor([(3 / 8) ** 0.5, (3 / 32) ** 0.5]))


@pytest.mark.parametrize(
    ("scale", "total_frames", "sums", "squares"),
    [
        (0.01, 2, [4, 8], [10, 40]),
        (0.5, 2, [4, 8], [10, 40]),
        (1.0, 3, [9, 18], [35, 140]),
        (-1.0, 3, [9, 18], [35, 140]),
    ],
)
def test_small_scaled_dataset_statistics(tmp_path, monkeypatch, scale, total_frames, sums, squares):
    monkeypatch.setitem(tables.dataset_classes, "CmvnTestDataset", _FbankDataset)
    monkeypatch.setitem(tables.batch_sampler_classes, "CmvnTestSampler", _BatchSampler)
    output = tmp_path / "cmvn.json"

    compute_audio_cmvn.main(
        dataset="CmvnTestDataset",
        dataset_conf={"batch_sampler": "CmvnTestSampler"},
        train_data_set_list="unused.jsonl",
        cmvn_file=str(output),
        scale=scale,
    )

    assert json.loads(output.read_text()) == {
        "total_frames": total_frames,
        "mean_stats": sums,
        "var_stats": squares,
    }


@pytest.mark.parametrize(
    ("scale", "message"),
    [
        (0, "scale=0"),
        (float("nan"), "finite"),
        (float("inf"), "finite"),
        (float("-inf"), "finite"),
    ],
)
def test_invalid_scale_rejected_without_writing_files(tmp_path, monkeypatch, scale, message):
    monkeypatch.setitem(tables.dataset_classes, "CmvnTestDataset", _FbankDataset)
    monkeypatch.setitem(tables.batch_sampler_classes, "CmvnTestSampler", _BatchSampler)

    with pytest.raises(ValueError, match=message):
        compute_audio_cmvn.main(
            dataset="CmvnTestDataset",
            dataset_conf={"batch_sampler": "CmvnTestSampler"},
            train_data_set_list="unused.jsonl",
            cmvn_file=str(tmp_path / "cmvn.json"),
            scale=scale,
        )
    assert not list(tmp_path.iterdir())
