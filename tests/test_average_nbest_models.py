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


def test_average_prefers_ranked_checkpoints_over_later_steps(tmp_path):
    scores = {"model.pt.ep1": 0.9, "model.pt.ep1.10": 0.6}
    torch.save(
        {"avg_keep_nbest_models_type": "acc", "val_acc_step_or_epoch": scores},
        tmp_path / "model.pt",
    )
    for name in scores:
        (tmp_path / name).touch()

    assert _get_checkpoint_paths(str(tmp_path), last_n=1) == [str(tmp_path / "model.pt.ep1")]
