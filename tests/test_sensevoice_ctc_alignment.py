"""CPU checks for the batched SenseVoice CTC alignment helper."""

import torch

from funasr.models.sense_voice.utils.ctc_alignment import ctc_forced_align


def test_ctc_large_labels_and_states_survive_traceback():
    targets = torch.tensor([[300, 301] * 70])
    # Include a stay, a blank and direct transitions between different labels.
    expected = torch.cat((torch.tensor([[300, 300, 302]]), targets[:, 1:]), dim=1)
    emissions = torch.full((1, expected.size(1), 303), -10.0)
    emissions[0, torch.arange(expected.size(1)), expected[0]] = 0.0
    aligned = ctc_forced_align(
        emissions, targets, torch.tensor([expected.size(1)]), torch.tensor([targets.size(1)]), blank=302
    )
    assert aligned.dtype == targets.dtype
    assert torch.equal(aligned, expected)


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


def test_ctc_padded_batch_matches_cropped_utterances():
    # An extra blank frame can change the best end state of the shorter item.
    emissions = torch.tensor([[[0.0, 8.0], [8.0, 0.0]]]).repeat(3, 1, 1)
    targets = torch.ones((3, 1), dtype=torch.int32)
    batch = ctc_forced_align(emissions, targets, torch.tensor([1, 2, 0]), torch.tensor(1))
    assert batch.dtype == targets.dtype
    assert batch.tolist() == [[1, 0], [1, 0], [0, 0]]
    for i, length in enumerate((1, 2)):
        single = ctc_forced_align(
            emissions[i : i + 1, :length], targets[i : i + 1], torch.tensor(length), torch.tensor([1])
        )
        assert torch.equal(batch[i, :length], single[0])
