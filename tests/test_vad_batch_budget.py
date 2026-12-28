"""VAD segments are batched within batch_size_s and batch_size_threshold_s."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _decode(recordings, device="cuda", **limits):
    """Return the segment lengths in seconds of every ASR batch, and the results."""
    from funasr.auto.auto_model import AutoModel

    am = AutoModel.__new__(AutoModel)
    am.model = MagicMock()
    am.vad_model = MagicMock()
    am.punc_model = None
    am.punc_kwargs = {}
    am.spk_model = None
    am.spk_kwargs = {}
    am.vad_kwargs = {}
    am.kwargs = {
        "device": device,
        "disable_pbar": True,
        "frontend": MagicMock(fs=1000),
        "fs": 1000,
        **limits,
    }
    am._store_base_configs()

    vad_result = []
    speech = []
    for index, lengths in enumerate(recordings):
        ends = np.cumsum(lengths) * 1000
        starts = ends - np.array(lengths) * 1000
        vad_result.append({"key": f"utt{index}", "value": np.stack([starts, ends], 1).tolist()})
        # Every sample holds the position of its segment.
        speech.append(np.repeat(np.arange(len(lengths)), np.array(lengths) * 1000))

    batches = []

    def mock_inference(data, input_len=None, model=None, kwargs=None, **cfg):
        if model is am.vad_model:
            return vad_result
        batches.append([len(sample) // 1000 for sample in data])
        return [{"text": str(sample[0])} for sample in data]

    am.inference = MagicMock(side_effect=mock_inference)
    with patch(
        "funasr.auto.auto_model.prepare_data_iterator",
        return_value=([item["key"] for item in vad_result], speech),
    ), patch(
        "funasr.auto.auto_model.load_audio_text_image_video", side_effect=lambda data, **_: data
    ):
        results = am.inference_with_vad("dummy_input")
    return batches, results


@pytest.mark.parametrize(
    "lengths, expected",
    [
        # One long turn after many short ones must not pad all of them to its length.
        ([2] * 10 + [50], [[2] * 10, [50]]),
        ([50] + [2] * 10, [[2] * 10, [50]]),
        ([10] * 8, [[10] * 6, [10] * 2]),
        ([5, 10, 15, 20, 25, 30], [[5, 10, 15], [20, 25], [30]]),
        # Longer than the whole budget.
        ([5, 5, 70], [[5, 5], [70]]),
    ],
)
def test_batches_stay_within_batch_size_s(lengths, expected):
    batches, results = _decode([lengths], batch_size_s=60, batch_size_threshold_s=100)

    assert batches == expected
    assert results[0]["text"].split() == [str(i) for i in range(len(lengths))]


def test_segments_over_the_threshold_are_decoded_alone():
    batches, _ = _decode([[5, 40, 5, 40]], batch_size_s=300, batch_size_threshold_s=30)

    assert batches == [[5, 5], [40], [40]]


def test_long_segment_does_not_raise_the_budget_of_later_recordings():
    batches, _ = _decode([[50], [5] * 6], batch_size_s=10, batch_size_threshold_s=60)

    assert batches == [[50], [5, 5], [5, 5], [5, 5]]


def test_cpu_decodes_segments_individually():
    batches, _ = _decode([[5, 5, 5]], device="cpu", batch_size_s=300, batch_size_threshold_s=60)

    assert batches == [[5], [5], [5]]
