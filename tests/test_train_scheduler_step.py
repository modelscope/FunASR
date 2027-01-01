"""Regression tests for scheduler stepping in funasr.bin.train."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from funasr.bin import train, train_ds


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        loss = (self.weight * x).pow(2).mean()
        stats = {"loss": loss.detach(), "acc": torch.tensor(1.0)}
        return loss, stats, torch.tensor(1.0)


class _BatchLoader:
    def __init__(self, num_batches):
        self.num_batches = num_batches
        self.batch_sampler = self

    def set_epoch(self, epoch):
        pass

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            yield {"x": torch.tensor(1.0)}


class _FixedDataloader:
    data_split_num = 1

    def __init__(self, **kwargs):
        self.train_batches = kwargs["dataset_conf"]["train_batches"]
        self.val_batches = kwargs["dataset_conf"].get("val_batches", 1)

    def build_iter(self, epoch, data_split_i=0, start_step=0):
        return _BatchLoader(self.train_batches), _BatchLoader(self.val_batches)


def _run_train(
    tmp_path, *, entry=train, accum_grad=2, max_epoch=2, train_batches=4, **scheduler_options
):
    recorded_lrs = []

    class _RecordingAdam(torch.optim.Adam):
        def step(self, closure=None):
            recorded_lrs.append(self.param_groups[0]["lr"])
            return super().step(closure=closure)

    def _build_model(**config):
        model = _TinyModel()
        return SimpleNamespace(
            model=model,
            kwargs=dict(config, model=model, tokenizer=None, frontend=None),
        )

    env = {"LOCAL_RANK": "0"}
    with (
        patch.dict(os.environ, env, clear=False),
        patch.object(entry, "AutoModel", side_effect=_build_model),
        patch.object(entry, "prepare_model_dir"),
        patch.object(train, "SummaryWriter", return_value=None),
        patch.dict(entry.optim_classes, {"adam": _RecordingAdam}),
        patch.dict(entry.tables.dataloader_classes, {"_FixedDataloader": _FixedDataloader}),
    ):
        os.environ.pop("WORLD_SIZE", None)
        entry.main(
            model="tiny",
            device="cpu",
            seed=0,
            output_dir=str(tmp_path),
            optim="adam",
            optim_conf={"lr": 0.001},
            dataset_conf={"dataloader": "_FixedDataloader", "train_batches": train_batches},
            train_conf={
                "max_epoch": max_epoch,
                "accum_grad": accum_grad,
                "resume": False,
                "log_interval": 100,
                "save_checkpoint_interval": 100,
                "validate_interval": 100,
                "avg_nbest_model": 1,
                "avg_keep_nbest_models_type": "loss",
            },
            **scheduler_options,
        )

    return recorded_lrs


@pytest.mark.parametrize("options", [{}, {"scheduler_conf": None}], ids=["missing", "null"])
def test_train_uses_warmuplr_defaults_without_scheduler_conf(tmp_path, options):
    recorded_lrs = _run_train(tmp_path, max_epoch=1, **options)

    assert recorded_lrs == pytest.approx([0.001 / 25000, 0.002 / 25000])


def test_train_warmuplr_steps_once_per_optimizer_update(tmp_path):
    """train.py must not step WarmupLR an extra time at the end of each epoch."""
    recorded_lrs = _run_train(
        tmp_path,
        scheduler="warmuplr",
        scheduler_conf={"warmup_steps": 3},
        accum_grad=2,
        max_epoch=2,
        train_batches=4,
    )

    ep1 = torch.load(tmp_path / "model.pt.ep1", map_location="cpu", weights_only=True)
    ep2 = torch.load(tmp_path / "model.pt.ep2", map_location="cpu", weights_only=True)

    assert int(ep1["optimizer"]["state"][0]["step"].item()) == 2
    assert ep1["scheduler"]["last_epoch"] == 2
    assert int(ep2["optimizer"]["state"][0]["step"].item()) == 4
    assert ep2["scheduler"]["last_epoch"] == 4

    expected_lrs = [
        0.001 / 3,
        0.002 / 3,
        0.001,
        0.001 * (3**0.5) * (4**-0.5),
    ]
    assert recorded_lrs == pytest.approx(expected_lrs)


def test_train_custom_lambdalr_steps_once_per_optimizer_update(tmp_path):
    """train.py must not step CustomLambdaLR an extra time at the end of each epoch."""
    recorded_lrs = _run_train(
        tmp_path,
        scheduler="custom_lambdalr",
        scheduler_conf={"warmup_steps": 3, "total_steps": 6},
        accum_grad=2,
        max_epoch=2,
        train_batches=4,
    )

    ep1 = torch.load(tmp_path / "model.pt.ep1", map_location="cpu", weights_only=True)
    ep2 = torch.load(tmp_path / "model.pt.ep2", map_location="cpu", weights_only=True)

    assert int(ep1["optimizer"]["state"][0]["step"].item()) == 2
    assert ep1["scheduler"]["last_epoch"] == 2
    assert int(ep2["optimizer"]["state"][0]["step"].item()) == 4
    assert ep2["scheduler"]["last_epoch"] == 4

    expected_lrs = [
        0.001 * (1 / 3),
        0.001 * (2 / 3),
        0.001 * 1.0,
        0.001 * (2 / 3),
    ]
    assert recorded_lrs == pytest.approx(expected_lrs)


@pytest.mark.parametrize("entry", [train, train_ds])
def test_empty_training_epoch_stops_before_validation(tmp_path, entry):
    with patch.object(entry.Trainer, "validate_epoch") as validate:
        with pytest.raises(ValueError, match="no training batches.*drop_last"):
            _run_train(tmp_path, entry=entry, max_epoch=1, train_batches=0)
        validate.assert_not_called()
    assert not list(tmp_path.glob("model.pt*"))


@pytest.mark.parametrize("entry", [train, train_ds])
def test_training_skips_empty_splits_but_not_an_empty_epoch(tmp_path, entry):
    def build_iter(self, epoch, data_split_i=0, start_step=0):
        # Only the middle split has data, and only in the first epoch.
        batches = 1 if epoch == 0 and data_split_i == 1 else 0
        return _BatchLoader(batches), _BatchLoader(1)

    with (
        patch.object(_FixedDataloader, "data_split_num", 3),
        patch.object(_FixedDataloader, "build_iter", build_iter),
        pytest.raises(ValueError, match="no training batches"),
    ):
        _run_train(tmp_path, entry=entry, max_epoch=2)
    assert (tmp_path / "model.pt.ep1").exists()
    assert not (tmp_path / "model.pt.ep2").exists()


@pytest.mark.parametrize("entry", [train, train_ds])
def test_resume_at_last_batch_still_finishes_epoch(tmp_path, entry):
    def resume(self, **kwargs):
        # Older checkpoints may store the split offset without step_in_epoch.
        self.start_step = 2

    with patch.object(entry.Trainer, "resume_checkpoint", resume):
        assert _run_train(tmp_path, entry=entry, train_batches=0, max_epoch=1) == []
    assert (tmp_path / "model.pt.ep1").exists()
