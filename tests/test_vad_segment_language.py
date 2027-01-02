"""The language of a VAD result lists what its segments detected, in order."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


@pytest.mark.parametrize(
    "segment_languages, expected",
    [
        (["Chinese", "Chinese", "Chinese"], "Chinese"),
        (["Chinese", "English", "English", "Chinese"], "Chinese,English,Chinese"),
        (["Chinese,English", "English"], "Chinese,English"),
        ([None, "English"], "English"),
        (["Chinese,English", None, "English,Chinese", "", "English"], "Chinese,English,Chinese,English"),
        ([None, None], None),
    ],
)
@patch("funasr.auto.auto_model.slice_padding_audio_samples")
@patch("funasr.auto.auto_model.load_audio_text_image_video")
@patch("funasr.auto.auto_model.prepare_data_iterator")
def test_vad_segment_languages_are_merged(
    mock_prep, mock_load, mock_slice, segment_languages, expected
):
    from funasr.auto.auto_model import AutoModel

    # The later segments are shorter, so they are decoded first.
    lengths = range(4000, 0, -500)
    segments = [[5000 * i, 5000 * i + lengths[i]] for i in range(len(segment_languages))]

    am = AutoModel.__new__(AutoModel)
    am.model = MagicMock()
    am.vad_model = MagicMock()
    am.punc_model = None
    am.punc_kwargs = {}
    am.spk_model = None
    am.spk_kwargs = {}
    am.cb_model = None
    am.spk_mode = None
    am.vad_kwargs = {}
    am.kwargs = {
        "batch_size_s": 300,
        "batch_size_threshold_s": 60,
        "device": "cpu",
        "disable_pbar": True,
        "frontend": MagicMock(fs=16000),
        "fs": 16000,
    }
    am._reset_runtime_configs = MagicMock()

    def mock_inference(data, input_len=None, model=None, kwargs=None, **cfg):
        if model is am.vad_model:
            return [{"key": "utt", "value": [list(s) for s in segments]}]
        results = []
        for sample in data:
            index = int(sample[0])
            segment_result = {"key": f"utt_{index}", "text": f"word{index}"}
            if index % 2 == 0:
                segment_result["raw_text"] = "" if index == 0 else f"raw{index}"
            # Qwen3-ASR leaves the language out when it detects none.
            if segment_languages[index] is not None:
                segment_result["language"] = segment_languages[index]
            results.append(segment_result)
        return results

    am.inference = MagicMock(side_effect=mock_inference)
    speech = np.zeros(16000 * 5 * len(segments), dtype=np.float32)
    mock_prep.return_value = (["utt"], [speech])
    mock_load.return_value = speech
    # Tag each sliced segment with its VAD index so the fake model knows which one it got.
    mock_slice.side_effect = lambda speech, speech_lengths, batch, *, sample_rate: (
        [np.full(16, segments.index(seg), dtype=np.float32) for seg, _ in batch],
        [16 for _ in batch],
    )

    from funasr.auto.auto_model import _join_vad_languages

    with patch("funasr.auto.auto_model._join_vad_languages", wraps=_join_vad_languages) as join:
        result = am.inference_with_vad("dummy_input")[0]

    assert result["text"].split() == [f"word{i}" for i in range(len(segments))]
    assert result["key"] == "utt"
    assert result["raw_text"] == " ".join(
        "" if i == 0 else f"raw{i}" for i in range(0, len(segments), 2)
    )
    if expected is None:
        assert "language" not in result
        join.assert_not_called()
    else:
        assert result["language"] == expected
        # Avoid splitting the entire accumulated language prefix per segment.
        join.assert_called_once()
