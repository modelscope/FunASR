"""Regression tests for the merge_length_s option of AutoModel.generate()."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np


VAD_SEGMENTS = [[0, 4000], [5000, 9000], [10000, 14000]]


class TestMergeVadLength(unittest.TestCase):
    def _make_auto_model(self, **init_kwargs):
        from funasr.auto.auto_model import AutoModel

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
            **init_kwargs,
        }
        am._store_base_configs()

        def mock_inference(data, input_len=None, model=None, kwargs=None, **cfg):
            if model is am.vad_model:
                return [{"key": "utt", "value": [list(s) for s in VAD_SEGMENTS]}]
            return [{"text": "x"} for _ in data]

        am.inference = MagicMock(side_effect=mock_inference)
        return am

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def _asr_segments(self, am, mock_prep, mock_load, mock_slice, **cfg):
        mock_prep.return_value = (["utt"], [np.zeros(16000 * 14, dtype=np.float32)])
        mock_load.return_value = np.zeros(16000 * 14, dtype=np.float32)
        mock_slice.side_effect = lambda speech, speech_lengths, segments, sample_rate: (
            [np.zeros(16000, dtype=np.float32) for _ in segments],
            [16000 for _ in segments],
        )

        am.inference_with_vad("dummy_input", merge_vad=True, **cfg)

        segments = []
        for call in mock_slice.call_args_list:
            segments.extend(seg for seg, _ in call.args[2])
        return sorted(segments)

    def test_default_merge_length_is_15_seconds(self):
        am = self._make_auto_model()
        self.assertEqual(self._asr_segments(am), [[0, 14000]])

    def test_generate_merge_length_s_is_applied(self):
        am = self._make_auto_model()
        self.assertEqual(self._asr_segments(am, merge_length_s=10), [[0, 9000], [9000, 14000]])

    def test_construction_merge_length_s_is_applied(self):
        am = self._make_auto_model(merge_length_s=10)
        self.assertEqual(self._asr_segments(am), [[0, 9000], [9000, 14000]])

    def test_generate_merge_length_s_overrides_construction_value(self):
        am = self._make_auto_model(merge_length_s=10)
        self.assertEqual(self._asr_segments(am, merge_length_s=15), [[0, 14000]])

    @patch(__name__ + ".VAD_SEGMENTS", [[770, 6040], [8920, 14100]])
    def test_nano_preserves_both_sides_of_a_long_pause(self):
        # Two speech regions in the 13.33 s window from issue #3702.
        am = self._make_auto_model(model="FunASRNano")
        self.assertEqual(self._asr_segments(am), VAD_SEGMENTS)
        self.assertEqual(self._asr_segments(am, merge_max_gap_s=None), [[770, 14100]])
        self.assertEqual(self._asr_segments(am, merge_max_gap_s=3), [[770, 14100]])
        self.assertEqual(self._asr_segments(am), VAD_SEGMENTS)

    def test_nano_still_merges_at_the_gap_limit(self):
        am = self._make_auto_model(model="FunASRNano")
        self.assertEqual(self._asr_segments(am), [[0, 14000]])
        self.assertEqual(self._asr_segments(am, merge_max_gap_s=0.999), VAD_SEGMENTS)

    def test_gap_override_without_changing_other_models_default(self):
        am = self._make_auto_model(model="SenseVoiceSmall", merge_max_gap_s=0.5)
        self.assertEqual(self._asr_segments(am), VAD_SEGMENTS)
        self.assertEqual(self._asr_segments(am, merge_max_gap_s=1.0), [[0, 14000]])
        am = self._make_auto_model(model="SenseVoiceSmall")
        with patch(__name__ + ".VAD_SEGMENTS", [[0, 1000], [12000, 14000]]):
            self.assertEqual(self._asr_segments(am), [[0, 14000]])

    def test_invalid_gap_values_are_rejected(self):
        am = self._make_auto_model(model="FunASRNano")
        for gap in (-1, float("nan"), float("inf"), True, "1"):
            with self.subTest(gap=gap), self.assertRaisesRegex(ValueError, "merge_max_gap_s"):
                self._asr_segments(am, merge_max_gap_s=gap)


if __name__ == "__main__":
    unittest.main()
