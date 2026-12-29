import torch

from funasr.models.specaug.mask_along_axis import MaskAlongAxis, MaskAlongAxisLFR


def test_time_masks_can_reach_the_last_frame_at_each_width():
    masker = MaskAlongAxis(mask_width_range=(1, 5), num_mask=1, dim="time")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        masked, _ = masker(torch.ones(256, 4, 2))

    # A four-frame mask elsewhere in the batch must not pin shorter masks to frame zero.
    zeros = masked[:, :, 0] == 0
    widths = zeros.sum(dim=1)
    assert set(widths[zeros[:, -1]].tolist()) == {1, 2, 3, 4}


def test_lfr_masks_reach_the_last_bin_and_repeat_across_stacked_frames():
    masker = MaskAlongAxisLFR(mask_width_range=(1, 2), num_mask=1, dim="freq", lfr_rate=3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        masked, _ = masker(torch.ones(64, 2, 12))

    blocks = masked.view(64, 2, 3, 4)
    assert (blocks[:, 0, 0, -1] == 0).any()
    assert torch.equal(blocks, blocks[:, :, :1, :].expand_as(blocks))
