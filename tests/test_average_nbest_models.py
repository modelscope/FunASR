import weakref

import pytest
import torch

from funasr.train_utils.average_nbest_models import _get_checkpoint_paths, average_checkpoints


@pytest.mark.parametrize("use_deepspeed", [False, True])
def test_average_latest_steps_without_ranking(tmp_path, use_deepspeed):
    def save(tag, value):
        path = tmp_path / tag
        if use_deepspeed:
            path.mkdir()
            path = path / "mp_rank_00_model_states.pt"
        torch.save({"state_dict": {"weight": torch.tensor(value)}}, path)

    # The epoch boundary precedes the step saves with the same epoch number.
    save("model.pt.ep9.500", 1.0)
    save("model.pt.ep10", 2.0)
    save("model.pt.ep10.9", 4.0)
    save("model.pt.ep10.100", 8.0)
    save("model.pt.ep10.200.tmp", 16.0)
    (tmp_path / "model.pt.ep11").mkdir()

    output = average_checkpoints(str(tmp_path), last_n=2, use_deepspeed=use_deepspeed)
    assert output is not None
    assert torch.load(output, weights_only=True)["state_dict"]["weight"].item() == 6.0


def test_average_releases_checkpoints_and_preserves_weight_types(tmp_path, monkeypatch):
    for epoch in range(1, 5):
        # The half-precision sum overflows even though its mean is representable.
        weight = torch.tensor([40000, epoch], dtype=torch.float16)
        state = {"weight": weight, "tied": weight, "steps": torch.tensor(epoch)}
        torch.save({"state_dict": state}, tmp_path / f"model.pt.ep{epoch}")

    load = torch.load
    loaded = []

    def track_load(*args, **kwargs):
        checkpoint = load(*args, **kwargs)
        loaded.append(weakref.ref(checkpoint["state_dict"]["weight"]))
        assert sum(ref() is not None for ref in loaded) <= 2
        return checkpoint

    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", track_load)
        output = average_checkpoints(str(tmp_path), last_n=5)

    state = load(output, weights_only=True)["state_dict"]
    expected = torch.tensor([40000, 2.5], dtype=torch.float16)
    torch.testing.assert_close(state["weight"], expected)
    torch.testing.assert_close(state["tied"], expected)
    torch.testing.assert_close(state["steps"], torch.tensor(10))


def test_average_keeps_counter_policy_when_dtypes_change(tmp_path):
    # The latest checkpoint is selected first when there are no ranking metrics.
    for epoch, state in (
        (1, {"counter": torch.tensor(4.0), "weight": torch.tensor(4)}),
        (2, {"counter": torch.tensor(8), "weight": torch.tensor(8.0)}),
    ):
        torch.save({"state_dict": state}, tmp_path / f"model.pt.ep{epoch}")

    output = average_checkpoints(str(tmp_path), last_n=2)
    state = torch.load(output, weights_only=True)["state_dict"]
    torch.testing.assert_close(state["counter"], torch.tensor(12.0))
    torch.testing.assert_close(state["weight"], torch.tensor(6.0))


def test_average_rejects_broadcastable_shapes(tmp_path):
    for epoch, size in enumerate([1, 3], start=1):
        state = {"weight": torch.ones(size)}
        torch.save({"state_dict": state}, tmp_path / f"model.pt.ep{epoch}")

    with pytest.raises(RuntimeError, match="weight"):
        average_checkpoints(str(tmp_path), last_n=2)


def test_average_prefers_ranked_checkpoints_over_later_steps(tmp_path):
    scores = {"model.pt.ep1": 0.9, "model.pt.ep1.10": 0.6}
    torch.save(
        {"avg_keep_nbest_models_type": "acc", "val_acc_step_or_epoch": scores},
        tmp_path / "model.pt",
    )
    for name in scores:
        (tmp_path / name).touch()

    assert _get_checkpoint_paths(str(tmp_path), last_n=1) == [str(tmp_path / "model.pt.ep1")]
