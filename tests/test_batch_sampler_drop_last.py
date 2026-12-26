import unittest
from unittest.mock import patch

from funasr.datasets.audio_datasets.samplers import (
    CustomDistributedBatchSampler,
    CustomDistributedBufferBatchSampler,
)


class _Dataset:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def get_source_len(self, index):
        return 1


class TestBatchSamplerDropLast(unittest.TestCase):
    def test_drop_last_keeps_only_full_batches(self):
        sampler = CustomDistributedBatchSampler(
            _Dataset(10), batch_size=4, drop_last=True, shuffle=False
        )
        batches = list(sampler)
        self.assertEqual(batches, [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(len(sampler), len(batches))

    def test_drop_last_with_shuffle_never_repeats_an_example(self):
        sampler = CustomDistributedBatchSampler(
            _Dataset(10), batch_size=4, drop_last=True, shuffle=True
        )
        seen = [i for batch in sampler for i in batch]
        self.assertEqual(len(seen), 8)
        self.assertEqual(len(set(seen)), 8)

    def test_drop_last_with_fewer_examples_than_one_batch_yields_nothing(self):
        sampler = CustomDistributedBatchSampler(
            _Dataset(3), batch_size=4, drop_last=True, shuffle=False
        )
        self.assertEqual(list(sampler), [])

    def test_without_drop_last_the_last_batch_is_padded(self):
        sampler = CustomDistributedBatchSampler(
            _Dataset(10), batch_size=4, drop_last=False, shuffle=False
        )
        self.assertEqual(list(sampler), [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 0, 1]])

    def test_buffer_sampler_drop_last_keeps_only_full_batches(self):
        sampler = CustomDistributedBufferBatchSampler(
            _Dataset(10), batch_size=4, drop_last=True, shuffle=False, sort_size=1024
        )
        self.assertEqual(list(sampler), [[0, 1, 2, 3], [4, 5, 6, 7]])

    def test_partial_sort_buffers_do_not_split_or_discard_batches(self):
        for drop_last in (True, False):
            for sort_size in (2, 5):
                with self.subTest(drop_last=drop_last, sort_size=sort_size):
                    sampler = CustomDistributedBufferBatchSampler(
                        _Dataset(10), batch_size=4, drop_last=drop_last,
                        shuffle=False, sort_size=sort_size,
                    )
                    batches = list(sampler)
                    expected = [[0, 1, 2, 3], [4, 5, 6, 7]]
                    if not drop_last:
                        expected.append([8, 9, 0, 1])
                    self.assertEqual(batches, expected)
                    self.assertEqual(len(sampler), len(batches))

    def test_buffer_sampler_drop_last_with_fewer_examples_than_one_batch(self):
        sampler = CustomDistributedBufferBatchSampler(
            _Dataset(3), batch_size=4, drop_last=True, shuffle=False, sort_size=1024
        )
        self.assertEqual(list(sampler), [])


class _AlternatingLengths(_Dataset):
    short_parity = 0

    def get_source_len(self, index):
        return 1 if index % 2 == self.short_parity else 10


class TestFilteredExampleShards(unittest.TestCase):
    def _rank(self, cls, dataset, rank, drop, cutoff=4):
        with patch("torch.distributed.get_rank", return_value=rank), patch(
            "torch.distributed.get_world_size", return_value=2
        ):
            return cls(dataset, batch_size=2, drop_last=drop, shuffle=False, max_token_length=cutoff)

    def test_length_filter_balances_eligible_examples_across_ranks(self):
        for cls in (CustomDistributedBatchSampler, CustomDistributedBufferBatchSampler):
            for drop, expected in (
                (True, [[[0, 4]], [[2, 6]]]),
                (False, [[[0, 4], [8, 2]], [[2, 6], [0, 4]]]),
            ):
                with self.subTest(sampler=cls.__name__, drop=drop):
                    ranks = [self._rank(cls, _AlternatingLengths(10), i, drop) for i in range(2)]
                    self.assertEqual([list(s) for s in ranks], expected)
                    self.assertEqual([len(s) for s in ranks], list(map(len, expected)))

    def test_all_filtered_gives_zero_length_and_no_batches(self):
        for cls in (CustomDistributedBatchSampler, CustomDistributedBufferBatchSampler):
            for drop in (True, False):
                for rank in range(2):
                    sampler = self._rank(cls, _AlternatingLengths(8), rank, drop, cutoff=0)
                    self.assertEqual((len(sampler), list(sampler)), (0, []))

    def test_set_epoch_refreshes_filtered_indices(self):
        data = _AlternatingLengths(8)
        sampler = self._rank(CustomDistributedBatchSampler, data, 0, True)
        self.assertEqual(list(sampler), [[0, 4]])
        data.short_parity = 1
        sampler.set_epoch(1)
        self.assertEqual(list(sampler), [[1, 5]])


if __name__ == "__main__":
    unittest.main()
