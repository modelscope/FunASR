"""Regression tests for AutoModel VAD punctuation and sentence timestamps."""

import copy
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import torch


class TestPuncModelNone(unittest.TestCase):
    """Test that inference_with_vad works when punc_model is None."""

    def _make_auto_model(self, punc_model=None, spk_model=None, spk_mode=None):
        """Create a minimal AutoModel instance with mocked dependencies."""
        from funasr.auto.auto_model import AutoModel

        am = AutoModel.__new__(AutoModel)
        am.model = MagicMock()
        am.vad_model = MagicMock()
        am.punc_model = punc_model
        if punc_model is not None:
            punc_model.jieba_usr_dict = None
            punc_model.punc_list = ["<unk>", "_", "，", "。", "？", "、"]
        am.punc_kwargs = {}
        am.spk_model = spk_model
        am.spk_kwargs = {}
        am.cb_model = None
        am.spk_mode = spk_mode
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
        return am

    def _setup_mocks(self, am, mock_slice, mock_load, mock_prep):
        """Configure standard mocks for a single-segment VAD + ASR flow."""
        # VAD returns one segment [0, 16000ms]
        vad_result = [{"key": "test_utt", "value": [[0, 16000]]}]
        # ASR returns text with timestamps
        asr_result = [{"text": "hello world", "timestamp": [[0, 500], [500, 1000]]}]

        call_count = [0]
        results_seq = [vad_result, asr_result]

        def mock_inference(data, input_len=None, model=None, kwargs=None, **cfg):
            idx = call_count[0]
            call_count[0] += 1
            if idx < len(results_seq):
                return results_seq[idx]
            return [{"text": ""}]

        am.inference = MagicMock(side_effect=mock_inference)
        mock_prep.return_value = (["test_utt"], [np.zeros(16000, dtype=np.float32)])
        mock_load.return_value = np.zeros(16000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_punc_model_none_basic(self, mock_prep, mock_load, mock_slice):
        """Basic inference with punc_model=None should not raise UnboundLocalError."""
        am = self._make_auto_model(punc_model=None)
        self._setup_mocks(am, mock_slice, mock_load, mock_prep)

        results = am.inference_with_vad("dummy_input")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["text"], "hello world")
        self.assertEqual(results[0]["key"], "test_utt")

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_sentence_timestamp_with_punc_model_none(self, mock_prep, mock_load, mock_slice):
        """sentence_timestamp=True with punc_model=None should not crash."""
        am = self._make_auto_model(punc_model=None)
        self._setup_mocks(am, mock_slice, mock_load, mock_prep)

        # This path previously caused UnboundLocalError on punc_res
        results = am.inference_with_vad("dummy_input", sentence_timestamp=True)

        self.assertEqual(len(results), 1)
        # sentence_info should be empty list since punc_res is unavailable
        self.assertEqual(results[0].get("sentence_info"), [])

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_vad_sentences_keep_local_surfaces_and_apply_offsets_once(
        self, mock_prep, mock_load, mock_slice
    ):
        am = self._make_auto_model()
        self._setup_mocks(am, mock_slice, mock_load, mock_prep)
        am.inference = MagicMock(side_effect=[
            [{"key": "test_utt", "value": [[120, 800], [1050, 1900]]}],
            [{"text": "<|ko|>하위", "timestamp": [[0, 100], [120, 280]], "words": ["하", "위"]}],
            [{"text": "<|ko|>문화를", "timestamp": [[50, 300]], "words": ["문화를"]}],
        ])

        result = am.inference_with_vad("dummy_input", sentence_timestamp="vad")[0]
        sentences = result["sentence_info"]
        self.assertEqual([s["text"] for s in sentences], ["하위", "문화를"])
        self.assertEqual([s["timestamp"] for s in sentences],
                         [[[120, 220], [240, 400]], [[1100, 1350]]])
        self.assertEqual(result["words"], ["하", "위", "문화를"])

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_sentence_timestamp_uses_vad_segments_when_asr_has_no_timestamps(
        self, mock_prep, mock_load, mock_slice
    ):
        """SenseVoice should expose its per-VAD text as timestamped sentences."""
        am = self._make_auto_model(punc_model=None)
        results_seq = [
            [{"key": "test_utt", "value": [[120, 800], [1050, 1900]]}],
            [{"text": "first phrase"}],
            [{"text": "second phrase"}],
        ]
        am.inference = MagicMock(side_effect=lambda *args, **kwargs: results_seq.pop(0))
        mock_prep.return_value = (["test_utt"], [np.zeros(32000, dtype=np.float32)])
        mock_load.return_value = np.zeros(32000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])

        results = am.inference_with_vad("dummy_input", sentence_timestamp=True)

        self.assertEqual(
            results[0]["sentence_info"],
            [
                {
                    "start": 120,
                    "end": 800,
                    "text": "first phrase",
                    "sentence": "first phrase",
                    "timestamp": [],
                },
                {
                    "start": 1050,
                    "end": 1900,
                    "text": "second phrase",
                    "sentence": "second phrase",
                    "timestamp": [],
                },
            ],
        )

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_vad_fallback_requires_punc_model_to_be_absent(
        self, mock_prep, mock_load, mock_slice
    ):
        am = self._make_auto_model(punc_model=MagicMock())
        results_seq = [
            [{"key": "test_utt", "value": [[120, 800]]}],
            [{"text": "phrase", "timestamps": []}],
        ]
        am.inference = MagicMock(side_effect=lambda *args, **kwargs: results_seq.pop(0))
        mock_prep.return_value = (["test_utt"], [np.zeros(16000, dtype=np.float32)])
        mock_load.return_value = np.zeros(16000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])

        results = am.inference_with_vad("dummy_input", sentence_timestamp=True)

        self.assertEqual(results[0]["sentence_info"], [])

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_punc_model_with_value_still_works(self, mock_prep, mock_load, mock_slice):
        """When punc_model is provided, punc_res should still be used normally."""
        punc_mock = MagicMock()
        am = self._make_auto_model(punc_model=punc_mock)

        vad_result = [{"key": "test_utt", "value": [[0, 16000]]}]
        asr_result = [{"text": "hello world", "timestamp": [[0, 500], [500, 1000]]}]
        punc_result = [{"text": "Hello, world.", "punc_array": [1, 2]}]

        call_count = [0]
        results_seq = [vad_result, asr_result, punc_result]

        def mock_inference(data, input_len=None, model=None, kwargs=None, **cfg):
            idx = call_count[0]
            call_count[0] += 1
            return results_seq[idx]

        am.inference = MagicMock(side_effect=mock_inference)
        mock_prep.return_value = (["test_utt"], [np.zeros(16000, dtype=np.float32)])
        mock_load.return_value = np.zeros(16000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])

        results = am.inference_with_vad("dummy_input")

        self.assertEqual(len(results), 1)
        # Text should be updated with punctuated version
        self.assertEqual(results[0]["text"], "Hello, world.")

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_sentence_timestamp_uses_asr_words_for_unspaced_text(
        self, mock_prep, mock_load, mock_slice
    ):
        """Sentence timestamps must align SenseVoice words with token timestamps."""
        am = self._make_auto_model(punc_model=MagicMock())
        vad_result = [{"key": "test_utt", "value": [[0, 2000]]}]
        asr_result = [
            {
                "text": "<|zh|><|NEUTRAL|><|Speech|><|woitn|>你好世界",
                "timestamp": [[0, 500], [500, 1000], [1000, 1500], [1500, 2000]],
                "words": ["你", "好", "世", "界"],
            }
        ]
        punc_result = [{"text": "你好，世界。", "punc_array": [1, 2, 1, 3]}]
        results_seq = [vad_result, asr_result, punc_result]

        def mock_inference(data, *args, **kwargs):
            if len(results_seq) == 1:
                self.assertEqual(data, "你好世界")
            return results_seq.pop(0)

        am.inference = MagicMock(side_effect=mock_inference)
        mock_prep.return_value = (["test_utt"], [np.zeros(2000, dtype=np.float32)])
        mock_load.return_value = np.zeros(32000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(32000, dtype=np.float32)], [32000])

        results = am.inference_with_vad(
            "dummy_input", sentence_timestamp=True, return_raw_text=True
        )

        self.assertEqual(
            results[0]["raw_text"],
            "<|zh|><|NEUTRAL|><|Speech|><|woitn|>你好世界",
        )
        self.assertEqual(
            results[0]["sentence_info"],
            [
                {
                    "text": "你好，",
                    "start": 0,
                    "end": 1000,
                    "timestamp": [[0, 500], [500, 1000]],
                    "raw_text": "你好",
                },
                {
                    "text": "世界。",
                    "start": 1000,
                    "end": 2000,
                    "timestamp": [[1000, 1500], [1500, 2000]],
                    "raw_text": "世界",
                },
            ],
        )

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_sentence_timestamp_aligns_words_across_vad_segments(
        self, mock_prep, mock_load, mock_slice
    ):
        """Every SenseVoice VAD prefix must be excluded from punctuation alignment."""
        am = self._make_auto_model(punc_model=MagicMock())
        tag = "<|zh|><|NEUTRAL|><|Speech|><|woitn|>"
        results_seq = [
            [{"key": "test_utt", "value": [[0, 1000], [1000, 2000]]}],
            [{"text": f"{tag}你好", "timestamp": [[0, 500], [500, 1000]], "words": ["你", "好"]}],
            [{"text": f"{tag}世界", "timestamp": [[0, 500], [500, 1000]], "words": ["世", "界"]}],
            [{"text": "你好，世界。", "punc_array": [1, 2, 1, 3]}],
        ]

        def mock_inference(data, *args, **kwargs):
            if len(results_seq) == 1:
                self.assertEqual(data, "你好世界")
            return results_seq.pop(0)

        am.inference = MagicMock(side_effect=mock_inference)
        mock_prep.return_value = (["test_utt"], [np.zeros(32000, dtype=np.float32)])
        mock_load.return_value = np.zeros(32000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])

        results = am.inference_with_vad("dummy_input", sentence_timestamp=True)

        self.assertEqual(
            [item["text"] for item in results[0]["sentence_info"]], ["你好，", "世界。"]
        )
        self.assertEqual(
            [item["timestamp"] for item in results[0]["sentence_info"]],
            [
                [[0, 500], [500, 1000]],
                [[1000, 1500], [1500, 2000]],
            ],
        )

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_sentence_timestamp_falls_back_to_vad_when_punctuation_alignment_fails(
        self, mock_prep, mock_load, mock_slice
    ):
        """A malformed long-audio punctuation array must not collapse all VAD segments."""
        am = self._make_auto_model(punc_model=MagicMock())
        tag = "<|zh|><|NEUTRAL|><|Speech|><|woitn|>"
        results_seq = [
            [{"key": "test_utt", "value": [[100, 1100], [1300, 2300]]}],
            [
                {
                    "text": f"{tag}第一句",
                    "timestamp": [[0, 300], [300, 600], [600, 900]],
                    "words": ["第", "一", "句"],
                }
            ],
            [
                {
                    "text": f"{tag}第二句",
                    "timestamp": [[0, 300], [300, 600], [600, 900]],
                    "words": ["第", "二", "句"],
                }
            ],
            [{"text": "第一句。第二句。", "punc_array": [3]}],
        ]
        am.inference = MagicMock(side_effect=lambda *args, **kwargs: results_seq.pop(0))
        mock_prep.return_value = (["test_utt"], [np.zeros(40000, dtype=np.float32)])
        mock_load.return_value = np.zeros(40000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])

        results = am.inference_with_vad("dummy_input", sentence_timestamp=True)

        self.assertEqual(
            results[0]["sentence_info"],
            [
                {
                    "start": 100,
                    "end": 1000,
                    "text": "第一句",
                    "sentence": "第一句",
                    "timestamp": [[100, 400], [400, 700], [700, 1000]],
                },
                {
                    "start": 1300,
                    "end": 2200,
                    "text": "第二句",
                    "sentence": "第二句",
                    "timestamp": [[1300, 1600], [1600, 1900], [1900, 2200]],
                },
            ],
        )

    def test_equal_token_counts_do_not_prove_timestamp_alignment(self):
        # The punctuation model joins the two digits and splits the Hangul word.
        # Both lists still have four entries, but the VAD boundary has moved.
        am = self._make_auto_model(punc_model=MagicMock())
        am.inference = MagicMock(side_effect=[
            [{"key": "bilingual", "value": [[100, 900], [1500, 2200]]}],
            # The shorter turn is decoded first.
            [{"text": "생각", "words": ["생각"], "timestamp": [[0, 700]]}],
            [{
                "text": "50元",
                "words": ["5", "0", "元"],
                "timestamp": [[0, 200], [200, 400], [400, 800]],
            }],
            [{"text": "50元。생각。", "punc_array": [1, 3, 1, 3]}],
        ])
        result = am.inference_with_vad(
            np.zeros(35200, dtype=np.float32), sentence_timestamp=True
        )[0]
        sentences = result["sentence_info"]
        self.assertEqual(
            [(s["text"], s["start"], s["end"]) for s in sentences],
            [("50元。", 100, 900), ("생각。", 1500, 2200)],
        )
        self.assertEqual(sentences[0]["timestamp"], [[100, 500], [500, 900]])
        self.assertEqual(sentences[1]["timestamp"], [[1500, 1850], [1850, 2200]])
        self.assertEqual(result["timestamp"], [[100, 300], [300, 500], [500, 900], [1500, 2200]])

    def test_speaker_turns_survive_punctuation_timestamp_mismatch(self):
        am = self._make_auto_model(
            punc_model=MagicMock(), spk_model=MagicMock(), spk_mode="punc_segment"
        )
        am.cb_model = MagicMock(return_value=np.array([0, 1]))
        # ASR times whole words while punctuation operates on individual characters.
        # The shorter second turn is decoded first.
        am.inference = MagicMock(
            side_effect=[
                [{"key": "dialogue", "value": [[100, 1300], [1500, 2300]]}],
                [{"text": "两点", "timestamp": [[50, 700]]}],
                [{"spk_embedding": torch.tensor([[0.0, 1.0]])}],
                [{"text": "几点", "timestamp": [[100, 1000]]}],
                [{"spk_embedding": torch.tensor([[1.0, 0.0]])}],
                [{"text": "几点？两点。", "punc_array": [1, 4, 1, 3]}],
            ]
        )

        result = am.generate(input=np.zeros(38400, dtype=np.float32))[0]

        self.assertEqual(result["text"], "几点？两点。")
        self.assertEqual(result["timestamp"], [[200, 1100], [1550, 2200]])
        turns = result["sentence_info"]
        self.assertEqual(
            [(s["text"], s["start"], s["end"], s["spk"]) for s in turns],
            [("几点", 200, 1100, 0), ("两点", 1550, 2200, 1)],
        )
        self.assertEqual([s["timestamp"] for s in turns], [[[200, 1100]], [[1550, 2200]]])
        self.assertEqual(am.spk_mode, "punc_segment")

    @patch(
        "funasr.auto.auto_model._get_punc_tokens",
        return_value=["aon", "storyi", "ca", "说", "差", "距"],
    )
    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_sentence_timestamp_splits_one_asr_word_across_punctuation_tokens(
        self, mock_prep, mock_load, mock_slice, _mock_get_punc_tokens
    ):
        """Punctuation token boundaries may occur inside one timestamped ASR word."""
        punc_model = MagicMock()
        punc_model.punc_list = None
        am = self._make_auto_model(punc_model=punc_model)
        tag = "<|zh|><|NEUTRAL|><|Speech|><|woitn|>"
        results_seq = [
            [{"key": "test_utt", "value": [[0, 1200]]}],
            [
                {
                    "text": f"{tag}aon storyica说差距",
                    "timestamp": [
                        [0, 100],
                        [100, 900],
                        [900, 1000],
                        [1000, 1100],
                        [1100, 1200],
                    ],
                    "words": ["aon", "storyica", "说", "差", "距"],
                }
            ],
            [
                {
                    "text": "aon storyica.说差距。",
                    "punc_array": [1, 1, 3, 1, 1, 3],
                }
            ],
        ]
        am.inference = MagicMock(side_effect=lambda *args, **kwargs: results_seq.pop(0))
        mock_prep.return_value = (["test_utt"], [np.zeros(19200, dtype=np.float32)])
        mock_load.return_value = np.zeros(19200, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(19200, dtype=np.float32)], [19200])

        results = am.inference_with_vad("dummy_input", sentence_timestamp=True)

        self.assertEqual(
            results[0]["sentence_info"],
            [
                {
                    "text": "aon storyica.",
                    "start": 0,
                    "end": 900,
                    "timestamp": [[0, 100], [100, 700], [700, 900]],
                },
                {
                    "text": "说差距。",
                    "start": 900,
                    "end": 1200,
                    "timestamp": [[900, 1000], [1000, 1100], [1100, 1200]],
                },
            ],
        )

    @patch(
        "funasr.auto.auto_model._get_punc_tokens",
        return_value=["你", "好", "真", "的"],
    )
    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_sentence_timestamp_ignores_sentencepiece_word_boundary_marker(
        self, mock_prep, mock_load, mock_slice, _mock_get_punc_tokens
    ):
        punc_model = MagicMock()
        punc_model.punc_list = None
        am = self._make_auto_model(punc_model=punc_model)
        tag = "<|zh|><|NEUTRAL|><|Speech|><|woitn|>"
        results_seq = [
            [{"key": "test_utt", "value": [[0, 2000]]}],
            [
                {
                    "text": f"{tag}你好真的",
                    "timestamp": [[0, 500], [500, 1000], [1000, 2000]],
                    "words": ["你", "好", "▁真的"],
                }
            ],
            [{"text": "你好，真的。", "punc_array": [1, 2, 1, 3]}],
        ]
        am.inference = MagicMock(side_effect=lambda *args, **kwargs: results_seq.pop(0))
        mock_prep.return_value = (["test_utt"], [np.zeros(32000, dtype=np.float32)])
        mock_load.return_value = np.zeros(32000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(32000, dtype=np.float32)], [32000])

        results = am.inference_with_vad("dummy_input", sentence_timestamp=True)

        self.assertEqual(
            results[0]["sentence_info"],
            [
                {
                    "text": "你好，",
                    "start": 0,
                    "end": 1000,
                    "timestamp": [[0, 500], [500, 1000]],
                },
                {
                    "text": "真的。",
                    "start": 1000,
                    "end": 2000,
                    "timestamp": [[1000, 1500], [1500, 2000]],
                },
            ],
        )

    def test_speaker_embeddings_are_joined_in_vad_order_without_copying_each_prefix(self):
        am = self._make_auto_model(spk_model=MagicMock(), spk_mode="vad_segment")
        am.cb_model = MagicMock(return_value=np.array([0, 0, 1, 0]))
        # Inference runs shortest first. The first turn has two speaker chunks.
        am.inference = MagicMock(side_effect=[
            [{"key": "utt", "value": [[0, 2100], [2100, 2900], [2900, 4100]]}],
            [{"text": "second"}],
            [{"spk_embedding": torch.tensor([[0.0, 2.0]])}],
            [{"text": "third"}],
            [{"spk_embedding": torch.tensor([[6.0, 0.0]])}],
            [{"text": "first"}],
            [{"spk_embedding": torch.tensor([[2.0, 0.0], [4.0, 0.0]])}],
        ])

        with patch("torch.cat", wraps=torch.cat) as cat:
            result = am.inference_with_vad(
                np.zeros(65600, dtype=np.float32), return_spk_center=True
            )[0]

        embeddings = am.cb_model.call_args.args[0]
        np.testing.assert_array_equal(embeddings, [[2, 0], [4, 0], [0, 2], [6, 0]])
        self.assertEqual([s["spk"] for s in result["sentence_info"]], [0, 1, 0])
        np.testing.assert_array_equal(result["spk_embedding_center"], [[4, 0], [0, 2]])
        self.assertNotIn("spk_embedding", result)
        # Each row can be copied once per segment and once for the recording.
        rows = sum(t.size(0) for call in cat.call_args_list for t in call.args[0])
        self.assertLessEqual(rows, 2 * len(embeddings))

    def test_bfloat16_speaker_embeddings_work_with_and_without_centers(self):
        from funasr.models.campplus.cluster_backend import ClusterBackend

        for return_center in (False, True):
            with self.subTest(return_spk_center=return_center):
                am = self._make_auto_model(spk_model=MagicMock(), spk_mode="vad_segment")
                am.cb_model = ClusterBackend()
                embedding = torch.tensor([[0.25, -0.5]], dtype=torch.bfloat16)
                am.inference = MagicMock(side_effect=[
                    [{"key": "utt", "value": [[100, 850]]}],
                    [{"text": "hello", "timestamp": [[50, 300]]}],
                    [{"spk_embedding": embedding}],
                ])

                result = am.inference_with_vad(
                    np.zeros(16000, dtype=np.float32), return_spk_center=return_center
                )[0]

                self.assertEqual(result["sentence_info"][0]["spk"], 0)
                self.assertEqual(result["sentence_info"][0]["timestamp"], [[150, 400]])
                self.assertNotIn("spk_embedding", result)
                self.assertEqual("spk_embedding_center" in result, return_center)
                if return_center:
                    center = result["spk_embedding_center"]
                    self.assertEqual(center.dtype, np.float32)
                    np.testing.assert_array_equal(center, [[0.25, -0.5]])

    @patch("funasr.auto.auto_model.distribute_spk")
    @patch("funasr.auto.auto_model.postprocess")
    @patch("funasr.auto.auto_model.sv_chunk")
    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_speaker_punc_segment_uses_aligned_words(
        self,
        mock_prep,
        mock_load,
        mock_slice,
        mock_sv_chunk,
        mock_postprocess,
        mock_distribute_spk,
    ):
        """Speaker punctuation segmentation must use the same SenseVoice alignment."""
        am = self._make_auto_model(
            punc_model=MagicMock(), spk_model=MagicMock(), spk_mode="punc_segment"
        )
        am.cb_model = MagicMock(return_value=np.array([0]))
        tag = "<|zh|><|NEUTRAL|><|Speech|><|woitn|>"
        results_seq = [
            [{"key": "test_utt", "value": [[0, 2000]]}],
            [
                {
                    "text": f"{tag}你好世界",
                    "timestamp": [[0, 500], [500, 1000], [1000, 1500], [1500, 2000]],
                    "words": ["你", "好", "世", "界"],
                }
            ],
            [{"spk_embedding": torch.tensor([[1.0, 0.0]])}],
            [{"text": "你好，世界。", "punc_array": [1, 2, 1, 3]}],
        ]

        def mock_inference(data, *args, **kwargs):
            if len(results_seq) == 1:
                self.assertEqual(data, "你好世界")
            return results_seq.pop(0)

        am.inference = MagicMock(side_effect=mock_inference)
        mock_prep.return_value = (["test_utt"], [np.zeros(32000, dtype=np.float32)])
        mock_load.return_value = np.zeros(32000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(32000, dtype=np.float32)], [32000])
        mock_sv_chunk.return_value = [[0.0, 2.0, np.zeros(32000, dtype=np.float32)]]
        mock_postprocess.return_value = [{"start": 0.0, "end": 2.0, "spk": 0}]

        results = am.inference_with_vad("dummy_input")

        self.assertEqual(
            [item["text"] for item in results[0]["sentence_info"]], ["你好，", "世界。"]
        )
        mock_distribute_spk.assert_called_once()

    @patch("funasr.auto.auto_model.distribute_spk")
    @patch("funasr.auto.auto_model.postprocess")
    @patch("funasr.auto.auto_model.sv_chunk")
    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_vad_sentences_with_speakers_do_not_change_speaker_mode(
        self, mock_prep, mock_load, mock_slice, mock_sv_chunk, mock_postprocess,
        mock_distribute_spk,
    ):
        am = self._make_auto_model(spk_model=MagicMock(), spk_mode="punc_segment")
        self._setup_mocks(am, mock_slice, mock_load, mock_prep)
        am.cb_model = MagicMock(return_value=np.array([0]))
        am.inference = MagicMock(side_effect=[
            [{"key": "test_utt", "value": [[100, 850]]}],
            [{"text": "<|ko|>문화를", "timestamp": [[50, 300]]}],
            [{"spk_embedding": torch.tensor([[1.0, 0.0]])}],
        ])
        mock_sv_chunk.return_value = [[0.1, 0.85, np.zeros(12000, dtype=np.float32)]]
        mock_postprocess.return_value = [{"start": 0.1, "end": 0.85, "spk": 0}]

        result = am.inference_with_vad("dummy_input", sentence_timestamp="vad")[0]
        self.assertEqual(am.spk_mode, "punc_segment")
        self.assertEqual(result["sentence_info"][0]["text"], "문화를")
        self.assertEqual(result["sentence_info"][0]["timestamp"], [[150, 400]])
        mock_distribute_spk.assert_called_once_with(result["sentence_info"], mock_postprocess.return_value)

    @patch("funasr.auto.auto_model.distribute_spk")
    @patch("funasr.auto.auto_model.postprocess")
    @patch("funasr.auto.auto_model.sv_chunk")
    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_no_timestamp_speaker_fallback_keeps_sentence_and_adds_text(
        self,
        mock_prep,
        mock_load,
        mock_slice,
        mock_sv_chunk,
        mock_postprocess,
        _mock_distribute_spk,
    ):
        """Speaker VAD fallback exposes documented text without dropping sentence."""
        am = self._make_auto_model(
            punc_model=None, spk_model=MagicMock(), spk_mode="vad_segment"
        )
        am.cb_model = MagicMock(return_value=np.array([0]))
        inference_calls = []
        results_seq = [
            [{"key": "test_utt", "value": [[0, 1000]]}],
            [{"text": "hello"}],
            [{"spk_embedding": torch.tensor([[1.0, 0.0]])}],
        ]

        def mock_inference(data, *args, **kwargs):
            inference_calls.append(kwargs)
            return results_seq.pop(0)

        am.inference = MagicMock(side_effect=mock_inference)
        mock_prep.return_value = (
            ["test_utt"],
            [np.zeros(16000, dtype=np.float32)],
        )
        mock_load.return_value = np.zeros(16000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])
        mock_sv_chunk.return_value = [
            [0.0, 1.0, np.zeros(16000, dtype=np.float32)]
        ]
        mock_postprocess.return_value = [{"start": 0.0, "end": 1.0, "spk": 0}]

        results = am.inference_with_vad("dummy_input")

        self.assertIs(inference_calls[1]["output_timestamp"], True)
        self.assertIs(inference_calls[1]["return_time_stamps"], True)
        sentence = results[0]["sentence_info"][0]
        self.assertEqual(sentence["text"], "hello")
        self.assertEqual(sentence["sentence"], "hello")

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_punctuation_preserves_english_surface_text(self, mock_prep, mock_load, mock_slice):
        """Timestamp/BPE units must not add spaces to contractions, URLs, or emails."""
        am = self._make_auto_model(punc_model=MagicMock())
        tag = "<|en|><|NEUTRAL|><|Speech|><|woitn|>"
        surface_text = "don't stop https://nature.com email@example.com"
        words = [
            "don",
            "'",
            "t",
            "stop",
            "https",
            ":",
            "/",
            "/",
            "nature",
            ".",
            "com",
            "email",
            "@",
            "example",
            ".",
            "com",
        ]
        mock_prep.return_value = (["test_utt"], [np.zeros(25600, dtype=np.float32)])
        mock_load.return_value = np.zeros(25600, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(25600, dtype=np.float32)], [25600])

        for en_post_proc in (False, True):
            with self.subTest(en_post_proc=en_post_proc):
                results_seq = [
                    [{"key": "test_utt", "value": [[0, 1600]]}],
                    [
                        {
                            "text": tag + surface_text,
                            "timestamp": [[i * 100, (i + 1) * 100] for i in range(len(words))],
                            "words": words,
                        }
                    ],
                    [
                        {
                            "text": " Don ' t stop. Https : / / nature .com. Email @ example .com.",
                            "punc_array": [1, 3, 1, 3],
                        }
                    ],
                ]

                def mock_inference(data, *args, **kwargs):
                    if len(results_seq) == 1:
                        self.assertEqual(data, surface_text)
                    return results_seq.pop(0)

                am.inference = MagicMock(side_effect=mock_inference)
                results = am.inference_with_vad(
                    "dummy_input",
                    sentence_timestamp=True,
                    en_post_proc=en_post_proc,
                )

                self.assertEqual(
                    results[0]["text"],
                    "don't stop. https://nature.com email@example.com.",
                )
                self.assertEqual(
                    [(item["start"], item["end"]) for item in results[0]["sentence_info"]],
                    [(0, 400), (400, 1600)],
                )
                self.assertEqual(
                    [item["text"] for item in results[0]["sentence_info"]],
                    ["don't stop.", "https://nature.com email@example.com."],
                )
                self.assertEqual(results[0]["sentence_info"][-1]["timestamp"][-1], [1100, 1600])

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_empty_asr_text_keeps_a_keyed_result(self, mock_prep, mock_load, mock_slice):
        """VAD speech that decodes to no text must not remove the input from the results."""
        for segments, asr_results in (
            ([[0, 1000]], [[{"text": ""}]]),
            ([[0, 1000], [2000, 3500]], [[{"text": ""}], [{"text": ""}]]),
        ):
            with self.subTest(segments=len(segments)):
                am = self._make_auto_model(punc_model=MagicMock())
                results_seq = [[{"key": "noise", "value": segments}], *asr_results]
                am.inference = MagicMock(side_effect=lambda *args, **kwargs: results_seq.pop(0))
                mock_prep.return_value = (["noise"], [np.zeros(16000, dtype=np.float32)])
                mock_load.return_value = np.zeros(16000, dtype=np.float32)
                mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])

                results = am.inference_with_vad("dummy_input", sentence_timestamp=True)

                self.assertEqual(results, [{"key": "noise", "text": "", "timestamp": []}])

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_empty_asr_text_keeps_input_order(self, mock_prep, mock_load, mock_slice):
        """Results stay aligned with a multi-input batch when one input has no text."""
        am = self._make_auto_model()
        results_seq = [
            [
                {"key": "first", "value": [[0, 1000]]},
                {"key": "noise", "value": [[0, 1000]]},
                {"key": "last", "value": [[0, 1000]]},
            ],
            [{"text": "hello", "timestamp": [[0, 500]]}],
            [{"text": ""}],
            [{"text": "world", "timestamp": [[0, 500]]}],
        ]
        am.inference = MagicMock(side_effect=lambda *args, **kwargs: results_seq.pop(0))
        mock_prep.return_value = (
            ["first", "noise", "last"],
            [np.zeros(16000, dtype=np.float32)] * 3,
        )
        mock_load.return_value = np.zeros(16000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])

        results = am.inference_with_vad("dummy_input")

        self.assertEqual([r["key"] for r in results], ["first", "noise", "last"])
        self.assertEqual([r["text"] for r in results], ["hello", "", "world"])

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_sentence_timestamp_ignores_empty_asr_words(self, mock_prep, mock_load, mock_slice):
        """Malformed word metadata must fall back to the existing aligned text."""
        am = self._make_auto_model(punc_model=MagicMock())
        results_seq = [
            [{"key": "test_utt", "value": [[0, 1000]]}],
            [
                {
                    "text": "你 好",
                    "timestamp": [[0, 500], [500, 1000]],
                    "words": ["你", ""],
                }
            ],
            [{"text": "你好。", "punc_array": [1, 3]}],
        ]
        am.inference = MagicMock(side_effect=lambda *args, **kwargs: results_seq.pop(0))
        mock_prep.return_value = (["test_utt"], [np.zeros(1000, dtype=np.float32)])
        mock_load.return_value = np.zeros(16000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])

        results = am.inference_with_vad("dummy_input", sentence_timestamp=True)

        self.assertEqual(results[0]["sentence_info"][0]["text"], "你好。")

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_sentence_timestamp_keeps_unpunctuated_tail_without_asr_words(
        self, mock_prep, mock_load, mock_slice
    ):
        am = self._make_auto_model(punc_model=MagicMock())
        results_seq = [
            [{"key": "test_utt", "value": [[0, 300]]}],
            [{"text": "hello world", "timestamp": [[0, 100], [100, 300]]}],
            [{"text": "hello world", "punc_array": [1, 1]}],
        ]
        am.inference = MagicMock(side_effect=lambda *args, **kwargs: results_seq.pop(0))
        mock_prep.return_value = (["test_utt"], [np.zeros(4800, dtype=np.float32)])
        mock_load.return_value = np.zeros(4800, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(4800, dtype=np.float32)], [4800])

        result = am.inference_with_vad(
            "dummy_input", sentence_timestamp=True, en_post_proc=True
        )

        self.assertEqual(
            [item["text"].strip() for item in result[0]["sentence_info"]],
            ["hello world"],
        )
        self.assertEqual(result[0]["sentence_info"][0]["timestamp"], [[0, 100], [100, 300]])

    @patch("funasr.auto.auto_model.slice_padding_audio_samples")
    @patch("funasr.auto.auto_model.load_audio_text_image_video")
    @patch("funasr.auto.auto_model.prepare_data_iterator")
    def test_sentence_timestamp_handles_unsized_punc_array(self, mock_prep, mock_load, mock_slice):
        """Malformed punctuation metadata must use normalized sentence output."""
        am = self._make_auto_model(punc_model=MagicMock())
        results_seq = [
            [{"key": "test_utt", "value": [[0, 1000]]}],
            [
                {
                    "text": "你 好",
                    "timestamp": [[0, 500], [500, 1000]],
                    "words": ["你", "好"],
                }
            ],
            [{"text": "你好。", "punc_array": 3}],
        ]
        am.inference = MagicMock(side_effect=lambda *args, **kwargs: results_seq.pop(0))
        mock_prep.return_value = (["test_utt"], [np.zeros(1000, dtype=np.float32)])
        mock_load.return_value = np.zeros(16000, dtype=np.float32)
        mock_slice.return_value = ([np.zeros(16000, dtype=np.float32)], [16000])

        results = am.inference_with_vad("dummy_input", sentence_timestamp=True)

        sentence = results[0]["sentence_info"][0]
        self.assertEqual(sentence["text"], "你好")
        self.assertEqual(sentence["timestamp"], [[0, 500], [500, 1000]])

    def _partial_vad_result(
        self, first_text, *, punctuation, speaker=False, mode="punc_segment"
    ):
        am = self._make_auto_model(
            punc_model=MagicMock() if punctuation else None,
            spk_model=MagicMock() if speaker else None,
            spk_mode=mode,
        )
        am.cb_model = MagicMock(return_value=np.array([0, 1]))
        chunks = iter([
            {"text": first_text},
            {"text": "<|en|>B2", "words": ["B", "2"], "timestamp": [[50, 150], [150, 350]]},
        ])

        def infer(data, input_len=None, model=None, kwargs=None, **cfg):
            if model is am.vad_model:
                # Both turns exceed the speaker smoother's 700 ms threshold.
                return [{"key": "mixed", "value": [[100, 900], [1100, 2000]]}]
            if model is am.model:
                return [next(chunks)]
            if model is am.spk_model:
                return [{"spk_embedding": torch.ones(1, 4)} for _ in data]
            if model is am.punc_model:
                if data == "B2":
                    return [{"text": "B2.", "punc_array": [3]}]
                self.assertEqual(data, "go B2")
                # Two punctuation tokens happen to match the number of timed pieces.
                return [{"text": "go, B2.", "punc_array": [2, 3]}]
            self.fail("Unexpected model")

        am.inference = infer
        result = am.inference_with_vad(
            np.zeros(32000, dtype=np.float32), sentence_timestamp=True
        )[0]
        self.assertEqual(am.spk_mode, mode)
        return result

    def test_partial_vad_timing_does_not_move_words_to_another_segment(self):
        for punctuation, speaker in [(True, False), (True, True), (False, False), (False, True)]:
            with self.subTest(punctuation=punctuation, speaker=speaker):
                result = self._partial_vad_result(
                    "<|en|>go", punctuation=punctuation, speaker=speaker
                )
                if punctuation:
                    self.assertEqual(result["text"], "go, B2.")
                self.assertEqual(result["words"], ["B", "2"])
                self.assertEqual(result["timestamp"], [[1150, 1250], [1250, 1450]])
                sentences = result["sentence_info"]
                self.assertEqual(
                    [(s["start"], s["end"]) for s in sentences], [(100, 900), (1150, 1450)]
                )
                self.assertEqual([s["text"] for s in sentences], ["go", "B2"])
                self.assertEqual(
                    [s["timestamp"] for s in sentences], [[], [[1150, 1250], [1250, 1450]]]
                )
                if speaker:
                    self.assertEqual([s["spk"] for s in sentences], [0, 1])

    def test_tag_only_segment_does_not_disable_punctuation_timing(self):
        result = self._partial_vad_result("<|en|><|Noise|>", punctuation=True)
        self.assertEqual([s["text"] for s in result["sentence_info"]], ["B2."])

    @patch("funasr.auto.auto_model.logging.error")
    def test_explicit_speaker_vad_mode_keeps_full_intervals_and_tags(self, error):
        for punctuation in (True, False):
            with self.subTest(punctuation=punctuation):
                result = self._partial_vad_result(
                    "<|en|>go", punctuation=punctuation, speaker=True, mode="vad_segment"
                )
                error.assert_not_called()
                sentences = result["sentence_info"]
                self.assertEqual([s["text"] for s in sentences], ["<|en|>go", "<|en|>B2"])
                self.assertEqual(
                    [(s["start"], s["end"]) for s in sentences], [(100, 900), (1100, 2000)]
                )

    def test_untimed_recording_keeps_the_speaker_mode_for_later_recordings(self):
        """A recording without timestamps must not change how later ones are split."""
        speech = {
            "text": "<|en|>hello bye",
            "words": ["hello", "bye"],
            "timestamp": [[0, 1500], [1500, 3000]],
        }

        def diarize(first):
            am = self._make_auto_model(
                punc_model=MagicMock(), spk_model=MagicMock(), spk_mode="punc_segment"
            )
            am.cb_model = lambda embeddings, oracle_num=None: np.array([0, 0, 1])
            recordings = iter([first, speech])

            def infer(data, input_len=None, model=None, kwargs=None, **cfg):
                if model is am.vad_model:
                    return [{"key": f"rec{i}", "value": [[0, 3000]]} for i in range(len(data))]
                if model is am.model:
                    return [copy.deepcopy(next(recordings))]
                if model is am.spk_model:
                    return [{"spk_embedding": torch.ones(1, 4)} for _ in data]
                if not data:
                    return [{"text": "", "punc_array": None}]
                return [{"text": "hello, bye.", "punc_array": [3, 3]}]

            am.inference = infer
            result = am.inference_with_vad([np.zeros(48000, dtype=np.float32)] * 2)[1]
            return [(s["text"], s["spk"]) for s in result["sentence_info"]]

        expected = [("hello.", 0), ("bye.", 1)]
        self.assertEqual(diarize(speech), expected)
        no_words = {"text": "<|nospeech|><|EMO_UNKNOWN|><|Event_UNK|><|woitn|>"}
        self.assertEqual(diarize(no_words), expected)

    def _check_vad_chunk_alignment(
        self, chunks, expected_texts, punc_input, *, speaker=False,
        raw_text=False, english=False, timestamps=None,
    ):
        """Keep model responses fixed; exercise real VAD merging and speaker assignment."""
        am = self._make_auto_model(
            punc_model=MagicMock(),
            spk_model=MagicMock() if speaker else None,
            spk_mode="punc_segment",
        )
        if speaker:
            am.cb_model = MagicMock(return_value=np.arange(len(chunks)))
        if timestamps is None:
            timestamps = [
                [[i * 200, (i + 1) * 200] for i in range(len(text.split()))]
                for text in chunks
            ]
        segments = []
        offset = 0
        for stamps in timestamps:
            segments.append([offset, offset + stamps[-1][1]])
            offset = segments[-1][1]
        order = iter(sorted(range(len(chunks)), key=lambda i: segments[i][1] - segments[i][0]))
        punc_array = []
        for i, stamps in enumerate(timestamps):
            punc_array.extend([1] * (len(stamps) - 1) + [3 if i == len(chunks) - 1 else 2])
        top_text = " ".join(expected_texts)

        def infer(data, input_len=None, model=None, kwargs=None, **cfg):
            if model is am.vad_model:
                return [{"key": "chunk_alignment", "value": [s[:] for s in segments]}]
            if model is am.model:
                self.assertEqual(len(data), 1)
                i = next(order)
                return [{"text": chunks[i], "timestamp": [t[:] for t in timestamps[i]]}]
            if model is am.spk_model:
                return [{"spk_embedding": torch.ones(1, 4)} for _ in data]
            if model is am.punc_model:
                self.assertEqual(data, punc_input)
                return [{"text": top_text, "punc_array": punc_array}]
            self.fail("Unexpected model")

        am.inference = infer
        result = am.inference_with_vad(
            np.zeros(offset * 16, dtype=np.float32),
            sentence_timestamp=True, return_raw_text=raw_text, en_post_proc=english,
        )[0]
        self.assertEqual(result["text"], top_text)
        sentences = result["sentence_info"]
        self.assertEqual([s["text"] for s in sentences], expected_texts)
        expected_all = []
        for i, sentence in enumerate(sentences):
            expected = [[a + segments[i][0], b + segments[i][0]] for a, b in timestamps[i]]
            expected_all.extend(expected)
            self.assertEqual(sentence["timestamp"], expected)
            self.assertEqual((sentence["start"], sentence["end"]), (expected[0][0], expected[-1][1]))
            if speaker:
                self.assertEqual(sentence["spk"], i)
        self.assertEqual(result["timestamp"], expected_all)
        if raw_text:
            self.assertEqual(result["raw_text"], " ".join(chunks))
        return result

    def test_chinese_vad_boundaries_preserve_timestamp_units(self):
        chunks = ["今 天 天 气 很 好", "我 们 去 公 园 吧"]
        for speaker in (False, True):
            for raw_text in (False, True):
                with self.subTest(speaker=speaker, raw_text=raw_text):
                    self._check_vad_chunk_alignment(
                        chunks, ["今天天气很好，", "我们去公园吧。"],
                        "今 天 天 气 很 好我 们 去 公 园 吧",
                        speaker=speaker, raw_text=raw_text,
                    )

    def test_chinese_vad_boundaries_restore_sorted_segments(self):
        for speaker in (False, True):
            with self.subTest(speaker=speaker):
                self._check_vad_chunk_alignment(
                    ["今 天 天 气 很 好", "我 们 去 公 园 吧", "一 起 出 发"],
                    ["今天天气很好，", "我们去公园吧，", "一起出发。"],
                    "今 天 天 气 很 好我 们 去 公 园 吧一 起 出 发",
                    speaker=speaker,
                )

    def test_chinese_vad_boundaries_remove_rich_tags_only_for_alignment(self):
        self._check_vad_chunk_alignment(
            ["<|zh|><|NEUTRAL|>今 天 天 气 很 好", "<|zh|>我 们 去 公 园 吧"],
            ["今天天气很好，", "我们去公园吧。"],
            "今 天 天 气 很 好我 们 去 公 园 吧",
            speaker=True, raw_text=True,
        )

    def test_mixed_vad_boundaries_preserve_timestamp_units(self):
        self._check_vad_chunk_alignment(
            ["你 好 hello", "world 我 来"],
            ["你好 hello，", "world 我来。"],
            "你 好 hello world 我 来",
            raw_text=True,
        )

    def test_english_vad_boundaries_preserve_timestamp_units(self):
        self._check_vad_chunk_alignment(
            ["hello world", "from funasr"],
            ["hello world,", "from funasr."],
            "hello world from funasr",
            english=True, raw_text=True,
        )

class TestCTTransformerPunctuation(unittest.TestCase):
    """Keep CT-Transformer text and punctuation-array endings consistent."""

    @patch("funasr.models.ct_transformer.model.load_audio_text_image_video")
    def test_forced_period_uses_sentence_end_id(self, mock_load):
        from funasr.models.ct_transformer.model import CTTransformer

        model = CTTransformer.__new__(CTTransformer)
        torch.nn.Module.__init__(model)
        model.jieba_usr_dict = None
        model.punc_list = ["<unk>", "_", "，", "。", "？", "、"]
        model.sentence_end_id = 3

        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda tokens: np.arange(len(tokens), dtype=np.int64)

        for punc_id in (1, 2, 5):
            for text in ("hello world", "你好"):
                with self.subTest(text=text, punc_id=punc_id):

                    def punc_forward(text, text_lengths, **kwargs):
                        logits = torch.zeros(1, text.shape[1], len(model.punc_list))
                        logits[:, :, punc_id] = 1
                        return logits, None

                    model.punc_forward = punc_forward
                    mock_load.return_value = [text]
                    results, _ = model.inference(
                        data_in=[text],
                        key=["test_utt"],
                        tokenizer=tokenizer,
                        device="cpu",
                        split_size=20,
                    )

                    self.assertTrue(results[0]["text"].endswith((".", "。")))
                    self.assertEqual(int(results[0]["punc_array"][-1]), model.sentence_end_id)


if __name__ == "__main__":
    unittest.main()
