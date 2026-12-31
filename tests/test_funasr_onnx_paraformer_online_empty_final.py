"""Final-result regressions; run with the standalone funasr-onnx dependencies."""

import unittest
from unittest.mock import Mock

import numpy as np

from funasr_onnx.paraformer_online_bin import Paraformer
from funasr_onnx.utils.frontend import WavFrontendOnline, SinusoidalPositionEncoderOnline


class ParaformerOnlineEmptyFinalTest(unittest.TestCase):
    def call_final(self, frames, results):
        # Keep __call__, cache preparation and overlap splitting real; no model files.
        model = Paraformer.__new__(Paraformer)
        model.chunk_size = [5, 10, 5]
        model.encoder_output_size = model.feats_dims = 1
        model.fsmn_layer = 0
        model.pe = Mock()
        model.pe.forward.side_effect = lambda feats, start_idx: feats
        model.extract_feat = Mock(return_value=(
            np.zeros((1, frames, 1), dtype=np.float32),
            np.array([frames], dtype=np.int32),
        ))
        model.infer = Mock(side_effect=results)
        cache = {}
        result = model(
            np.zeros(9600, dtype=np.float32),
            param_dict={"cache": cache, "is_final": True},
        )
        self.assertEqual(model.infer.call_count, len(results))
        self.assertTrue(cache["last_chunk"])
        return result

    def test_split_final_without_results(self):
        result = self.call_final(10, [[], []])
        self.assertEqual(result, [])
        # The official demo consumes any nonempty result this way.
        final_result = ""
        if len(result) > 0:
            final_result += result[0]["preds"][0]
        self.assertEqual(final_result, "")

    def test_split_final_with_only_one_result(self):
        for results in (
            [[{"preds": ("hello", ["hello"])}], []],
            [[], [{"preds": ("hello", ["hello"])}]],
        ):
            with self.subTest(results=results):
                result = self.call_final(10, results)
                self.assertEqual(result, [{"preds": ["hello", ["hello"]]}])
                self.assertIsInstance(result[0]["preds"], list)

    def test_split_final_merges_both_results(self):
        result = self.call_final(10, [
            [{"preds": ("hello", ["hello"])}],
            [{"preds": (" world", ["world"])}],
        ])
        self.assertEqual(result, [{"preds": ["hello world", ["hello", "world"]]}])
        self.assertIsInstance(result[0]["preds"], list)

    def test_single_final_with_result(self):
        expected = [{"preds": ("hello", ["hello"])}]
        result = self.call_final(5, [expected])
        self.assertIs(result, expected)
        self.assertIsInstance(result[0]["preds"], tuple)

    def test_single_final_with_empty_text(self):
        expected = [{"preds": ("", [])}]
        result = self.call_final(5, [expected])
        self.assertIs(result, expected)
        self.assertIsInstance(result[0]["preds"], tuple)


class ParaformerOnlineShortChunkTest(unittest.TestCase):
    @staticmethod
    def make_model():
        # Keep the frontend, positions, cache and overlap real; replace model inference only.
        model = Paraformer.__new__(Paraformer)
        model.chunk_size = [5, 10, 5]
        model.encoder_output_size = 4
        model.feats_dims = 28
        model.fsmn_layer = 0
        model.pe = SinusoidalPositionEncoderOnline()
        model.frontend = WavFrontendOnline(
            n_mels=4, lfr_m=7, lfr_n=6, dither=0.0, cmvn_file=None,
        )
        model.infer = Mock(return_value=[{"preds": ("hello", ["hello"])}])
        return model

    def test_large_packets_match_one_stride_per_call(self):
        def decode(audio, packet):
            model = self.make_model()
            cache = {}
            windows, text, tokens = [], [], []

            def infer(feats, lengths, cache):
                self.assertEqual(lengths.tolist(), [feats.shape[1]])
                windows.append((feats, cache["is_final"], cache["last_chunk"]))
                marker = str(len(windows))
                return [{"preds": (marker, [marker])}]

            model.infer = infer
            for start in range(0, len(audio), packet):
                params = {"cache": cache, "is_final": start + packet >= len(audio)}
                result = model(audio[start : start + packet], param_dict=params)
                self.assertEqual(len(result), 1)
                text.append(result[0]["preds"][0])
                tokens.extend(result[0]["preds"][1])
            return windows, "".join(text), tokens

        stride = 9600
        audio = (0.1 * np.sin(np.arange(4 * stride) * 0.2)).astype(np.float32)
        for samples, packet in (
            (3 * stride, 2 * stride),
            (4 * stride, 4 * stride),
            (3 * stride + 2400, 2 * stride),
        ):
            with self.subTest(samples=samples, packet=packet):
                expected, text, tokens = decode(audio[:samples], stride)
                actual, merged_text, merged_tokens = decode(audio[:samples], packet)
                self.assertEqual((merged_text, merged_tokens), (text, tokens))
                self.assertEqual(len(actual), len(expected))
                for got, want in zip(actual, expected):
                    self.assertEqual(got[1:], want[1:])
                    np.testing.assert_allclose(got[0], want[0], rtol=1e-4)

    def test_short_final_chunk_keeps_every_frame(self):
        audio = (0.1 * np.sin(np.arange(10559) * 2 * np.pi * 440 / 16000)).astype(np.float32)
        for samples, split in (
            (400, 0), (879, 480), (9601, 9600), (10000, 9600), (10559, 9600), (10559, 10559),
        ):
            with self.subTest(samples=samples, split=split):
                model = self.make_model()
                expected, _ = model.frontend.extract_fbank(
                    audio[None, :samples], np.array([samples]), is_final=True
                )
                feats = []
                model.pe = Mock()
                model.pe.forward.side_effect = lambda x, start_idx: feats.append(x / 2) or x
                cache = {}
                if split:
                    model(audio[:split], param_dict={"cache": cache})
                model(audio[split:samples], param_dict={"cache": cache, "is_final": True})
                np.testing.assert_allclose(np.concatenate(feats, axis=1), expected, rtol=1e-4)
                self.assertTrue(cache["last_chunk"])
                self.assertEqual(cache["frontend"], (None, [], None))

    def test_first_chunk_without_lfr_frame_returns_no_result(self):
        # A 25 ms fbank window needs 400 samples; the first LFR frame needs 880 unless it is final.
        for final, sizes in (
            (False, (0, 1, 160, 320, 399, 400, 480, 560, 879)),
            (True, (0, 1, 160, 320, 399)),
        ):
            for samples in sizes:
                with self.subTest(final=final, samples=samples):
                    model = self.make_model()
                    cache = {}
                    result = model(np.zeros(samples, np.float32),
                                   param_dict={"cache": cache, "is_final": final})
                    self.assertEqual(result, [])
                    self.assertNotIn("feats", cache)
                    model.infer.assert_not_called()
                    if final:
                        self.assertEqual(cache["frontend"], (None, [], None))

    def test_short_chunks_preserve_audio_until_first_lfr_frame(self):
        audio = (0.1 * np.sin(np.arange(960) * 2 * np.pi * 440 / 16000)).astype(np.float32)
        model = self.make_model()
        cache = {}
        for start in range(0, 800, 160):
            self.assertEqual(model(audio[start:start + 160], param_dict={"cache": cache}), [])
        model.infer.assert_not_called()
        self.assertEqual(model(audio[800:], param_dict={"cache": cache}),
                         [{"preds": ("hello", ["hello"])}])
        self.assertEqual(cache["start_idx"], 1)
        reference = self.make_model()
        reference(audio, param_dict={"cache": {}})
        np.testing.assert_allclose(model.infer.call_args.args[0], reference.infer.call_args.args[0])
        np.testing.assert_array_equal(model.infer.call_args.args[1], [11])

    def test_empty_final_flushes_buffered_frontend_frames(self):
        for samples in (400, 480, 560, 879):
            with self.subTest(samples=samples):
                model = self.make_model()
                cache = {}
                self.assertEqual(model(np.zeros(samples, np.float32), param_dict={"cache": cache}), [])
                result = model(np.zeros(0, np.float32), param_dict={"cache": cache, "is_final": True})
                self.assertEqual(result, [{"preds": ("hello", ["hello"])}])
                self.assertTrue(cache["last_chunk"])
                model.infer.assert_called_once()
                self.assertEqual(cache["frontend"], (None, [], None))

    def test_frontend_empty_final_does_not_reemit_left_context(self):
        for samples in (880, 1040, 1200, 2000):
            with self.subTest(samples=samples):
                frontend = self.make_model().frontend
                audio = np.ones((1, samples), dtype=np.float32)
                first, _ = frontend.extract_fbank(audio, np.array([samples]))
                self.assertGreater(first.size, 0)
                tail, lengths = frontend.extract_fbank(audio[:, :0], np.array([0]), is_final=True)
                self.assertEqual(tail.size, 0)
                self.assertFalse(lengths.any())
                self.assertIsNone(frontend.input_cache)
                self.assertEqual(frontend.lfr_splice_cache, [])
                self.assertIsNone(frontend.reserve_waveforms)

    def test_empty_final_still_decodes_existing_overlap_cache(self):
        model = self.make_model()
        cache = {}
        model(np.zeros(9600, np.float32), param_dict={"cache": cache})
        expected_feats = cache["feats"].copy()
        model.infer.reset_mock()
        result = model(np.zeros(0, np.float32), param_dict={"cache": cache, "is_final": True})
        self.assertEqual(result, [{"preds": ("hello", ["hello"])}])
        self.assertTrue(cache["last_chunk"])
        model.infer.assert_called_once()
        np.testing.assert_array_equal(model.infer.call_args.args[0], expected_feats)

    def test_short_final_does_not_contaminate_next_stream(self):
        model = self.make_model()
        self.assertEqual(model(np.ones(320, np.float32), param_dict={"is_final": True}), [])
        model(np.zeros(960, np.float32), param_dict={"cache": {}})
        reference = self.make_model()
        reference(np.zeros(960, np.float32), param_dict={"cache": {}})
        np.testing.assert_array_equal(model.infer.call_args.args[0], reference.infer.call_args.args[0])

    def test_short_final_after_features_does_not_contaminate_next_stream(self):
        audio = (0.1 * np.sin(np.arange(10560) * 2 * np.pi * 440 / 16000)).astype(np.float32)
        next_audio = (0.05 * np.sin(np.arange(9600) * 2 * np.pi * 800 / 16000)).astype(np.float32)
        reference = self.make_model()
        reference(next_audio, param_dict={"cache": {}})
        for samples in (0, 1, 500, 959, 960):
            with self.subTest(samples=samples):
                model = self.make_model()
                cache = {}
                model(audio[:9600], param_dict={"cache": cache})
                model(audio[9600 : 9600 + samples], param_dict={"cache": cache, "is_final": True})
                self.assertTrue(cache["last_chunk"])
                model(next_audio, param_dict={"cache": {}})
                np.testing.assert_array_equal(
                    model.infer.call_args.args[0], reference.infer.call_args.args[0]
                )

    def test_interleaved_streams_keep_their_own_audio(self):
        t = np.arange(24000) / 16000
        streams = [(0.1 * np.sin(2 * np.pi * hz * t)).astype(np.float32) for hz in (300, 800)]

        def decode(model, indexes):
            caches = {i: {} for i in indexes}
            inputs = {i: [] for i in indexes}
            for start in range(0, 24000, 4000):
                for i in indexes:
                    model.infer.reset_mock()
                    model(streams[i][start : start + 4000],
                          param_dict={"cache": caches[i], "is_final": start == 20000})
                    inputs[i] += [call.args[0] for call in model.infer.call_args_list]
            return inputs

        together = decode(self.make_model(), [0, 1])
        for i in (0, 1):
            alone = decode(self.make_model(), [i])[i]
            self.assertEqual(len(together[i]), len(alone))
            for actual, expected in zip(together[i], alone):
                np.testing.assert_array_equal(actual, expected)

    def test_empty_nonfinal_call_preserves_existing_cache(self):
        model = self.make_model()
        cache = {}
        model(np.zeros(9600, np.float32), param_dict={"cache": cache})
        expected_feats = cache["feats"].copy()
        expected_start = cache["start_idx"]
        model.infer.reset_mock()
        self.assertEqual(model(np.zeros(0, np.float32), param_dict={"cache": cache}), [])
        self.assertEqual(cache["start_idx"], expected_start)
        np.testing.assert_array_equal(cache["feats"], expected_feats)
        model.infer.assert_not_called()

    def test_shaped_zero_frame_features_skip_inference(self):
        model = self.make_model()
        model.extract_feat = Mock(return_value=(np.empty((1, 0, 28), np.float32), np.array([0], np.int32)))
        self.assertEqual(model(np.zeros(0, np.float32), param_dict={"is_final": True}), [])
        model.infer.assert_not_called()


class ParaformerOnlineTextTest(unittest.TestCase):
    def test_joined_chunks_keep_the_spaces_between_english_words(self):
        # Everything around the ONNX sessions stays real; decode returns the pieces of a chunk.
        model = Paraformer.__new__(Paraformer)
        model.fsmn_lorder = 1
        model.ort_encoder_infer = Mock(return_value=(None, None, None))
        model.cif_search = Mock(return_value=(np.zeros((1, 2, 1)), np.array([2])))
        model.ort_decoder_infer = Mock(return_value=(None, None))
        chunks = [["he", "tri@@"], ["ed", "to"], ["think"], ["开", "放"], ["wi@@", "fi"]]
        model.decode = Mock(side_effect=[[chunk] for chunk in chunks])
        cache = {"decoder_fsmn": []}
        results = [model.infer(None, None, cache)[0]["preds"] for _ in chunks]
        texts = [text for text, _ in results]
        self.assertEqual(texts, ["he tri", "ed to", " think", "开放", "wifi"])
        self.assertEqual(results[2], (" think", ["think"]))


if __name__ == "__main__":
    unittest.main()
