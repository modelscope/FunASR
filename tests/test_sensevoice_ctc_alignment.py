"""CPU checks for the batched SenseVoice CTC alignment helper."""

import torch

from funasr.models.sense_voice.utils.ctc_alignment import ctc_forced_align


def test_ctc_padding_does_not_modify_reusable_targets():
    targets = torch.tensor([[1, -1], [1, 2]])
    original = targets.clone()
    ctc_forced_align(torch.zeros(2, 4, 3), targets, torch.tensor([3, 4]), torch.tensor([1, 2]))
    assert torch.equal(targets, original)


def test_ctc_empty_axes_and_nonzero_blank():
    empty = torch.empty((2, 0), dtype=torch.int32)
    lengths = torch.zeros(2, dtype=torch.long)
    result = ctc_forced_align(torch.zeros(2, 4, 3), empty, torch.tensor([4, 2]), lengths, blank=2)
    assert result.dtype == empty.dtype
    assert result.tolist() == [[2] * 4, [2] * 4]

    no_frames = ctc_forced_align(torch.zeros(2, 0, 3), empty, lengths, lengths)
    assert no_frames.shape == (2, 0)
