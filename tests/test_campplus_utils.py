"""Speaker assignment uses the actual overlap with each sentence."""

from itertools import permutations

import numpy as np
import pytest
import torch

from funasr.models.campplus.utils import distribute_spk, postprocess
from funasr.utils.timestamp_tools import timestamp_sentence, timestamp_sentence_en


def test_distribute_spk_handles_overlapping_turns_and_out_of_order_sentences():
    timeline = [(0, 2, 7), (1, 3, 9), (3, 4, 7), (5, 6, 1)]
    sentences = [
        {"start": 4000, "end": 5000},  # touches two turns without overlapping either
        {"start": 500, "end": 4000},  # speaker 7 wins across two turns
        {"start": 1000, "end": 2000},  # tie goes to the first turn
        {"start": 2000, "end": 3000},
    ]
    assert [s["spk"] for s in distribute_spk(sentences, timeline)] == [0, 7, 7, 9]


def test_distribute_spk_keeps_long_turn_containing_a_shorter_one():
    timeline = [(0, 10, 7), (1, 2, 9), (3, 4, 5)]
    sentences = [{"start": 6000, "end": 9000}]
    assert distribute_spk(sentences, timeline)[0]["spk"] == 7


def test_distribute_spk_does_not_double_count_the_first_overlap():
    sentences = [{"start": 0, "end": 10000, "text": "first and second"}]

    result = distribute_spk(sentences, [(0, 4, 0), (4, 10, 1)])

    assert result == [{"start": 0, "end": 10000, "text": "first and second", "spk": 1}]


@pytest.mark.parametrize(
    "timeline",
    list(permutations([(0, 2, 7), (2, 5, 9), (5, 7, 7), (7, 10, 9)])),
)
def test_distribute_spk_totals_nonconsecutive_turns_independent_of_order(timeline):
    sentences = [{"start": 0, "end": 10000}]

    assert distribute_spk(sentences, timeline) == [{"start": 0, "end": 10000, "spk": 9}]


@pytest.mark.parametrize(
    ("timeline", "expected"),
    [
        ([(0, 2, 7), (2, 7, 9), (7, 10, 7)], 7),
        ([(2, 7, 9), (0, 2, 7), (7, 10, 7)], 9),
        ([(-2, 0, 9), (0, 5, 7), (5, 10, 9)], 7),
    ],
)
def test_distribute_spk_breaks_total_ties_by_first_positive_overlap(timeline, expected):
    assert distribute_spk([{"start": 0, "end": 10000}], timeline) == [
        {"start": 0, "end": 10000, "spk": expected}
    ]


def test_distribute_spk_clips_to_each_sentence_and_preserves_objects():
    first = {"start": 4000, "end": 6000, "text": "clipped", "spk": 99}
    second = {"start": 6000, "end": 7000, "timestamp": [[6000, 7000]]}
    sentences = [first, second]
    timeline = [(0, 4, 8), (4, 5.5, np.int64(3)), (5.5, 100, np.int64(9))]

    result = distribute_spk(sentences, timeline)

    assert result is sentences
    assert result[0] is first
    assert result[1] is second
    assert result == [
        {"start": 4000, "end": 6000, "text": "clipped", "spk": 3},
        {"start": 6000, "end": 7000, "timestamp": [[6000, 7000]], "spk": 9},
    ]
    assert type(first["spk"]) is int
    assert type(second["spk"]) is int


@pytest.mark.parametrize("timeline", [[], [(0, 1, 8), (2, 3, 9)]])
def test_distribute_spk_defaults_to_zero_without_positive_overlap(timeline):
    assert distribute_spk([{"start": 1000, "end": 2000}], timeline) == [
        {"start": 1000, "end": 2000, "spk": 0}
    ]


def test_distribute_spk_accepts_empty_sentences():
    sentences = []
    assert distribute_spk(sentences, [(0, 1, 7)]) is sentences


@pytest.mark.parametrize(
    ("splitter", "words", "tail"),
    [
        (timestamp_sentence, "你 好 吗", "吗。"),
        (timestamp_sentence_en, "hello world again", "again."),
    ],
)
def test_distribute_spk_preserves_untimed_tail(splitter, words, tail):
    sentences = splitter([1, 3, 3], [[0, 100], [100, 200]], words)

    result = distribute_spk(sentences, [(0, 1, 7)])

    assert result[0]["spk"] == 7
    assert result[1] == {
        "text": tail,
        "start": None,
        "end": None,
        "timestamp": [None],
        "spk": 0,
    }


@pytest.mark.parametrize(("start", "end"), [(None, 100), (0, None)])
def test_distribute_spk_skips_incomplete_interval_and_continues(start, end):
    sentences = [{"start": start, "end": end, "spk": 9}, {"start": 100, "end": 200}]

    assert distribute_spk(sentences, [(0, 1, 7)]) == [
        {"start": start, "end": end, "spk": 0},
        {"start": 100, "end": 200, "spk": 7},
    ]


@pytest.mark.parametrize("as_tensor", [False, True])
def test_postprocess_assigns_noise_chunks_to_the_closest_speaker(as_tensor):
    # HDBSCAN labels chunks outside every cluster with -1.
    labels = np.array([3, 3, -1, 3, 5, -1, 5, 5])
    embeddings = np.array(
        [[4, 0], [4, 0], [0.9, 0.5], [4, 0], [0, 1], [0.5, 0.9], [0, 1], [0, 1]],
        dtype=np.float32,
    )
    original_labels = labels.copy()
    segments = [[float(i), float(i + 1), None] for i in range(len(labels))]

    timeline, centers = postprocess(
        segments,
        None,
        labels,
        torch.from_numpy(embeddings) if as_tensor else embeddings,
        return_spk_center=True,
    )

    assert [[start, end, int(spk)] for start, end, spk in timeline] == [
        [0, 4, 0],
        [4, 8, 1],
    ]
    assert len(centers) == 2
    np.testing.assert_array_equal(labels, original_labels)


def test_postprocess_treats_only_noise_as_one_speaker():
    timeline = postprocess(
        [[0.0, 1.0, None], [1.0, 2.0, None]], None, np.array([-1, -1]), np.eye(2)
    )

    assert timeline == [[0, 2, 0]]
