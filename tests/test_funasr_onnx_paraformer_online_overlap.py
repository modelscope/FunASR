"""Run against an installed funasr-onnx package."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

if importlib.util.find_spec("funasr_onnx") is None:
    raise unittest.SkipTest("Install the standalone funasr-onnx distribution first.")

from funasr_onnx.paraformer_online_bin import Paraformer
from funasr_onnx.utils.frontend import SinusoidalPositionEncoderOnline


def make_model(chunk_size):
    model = Paraformer.__new__(Paraformer)
    model.chunk_size = chunk_size
    return model


def make_cache(chunk_size, is_final, last_chunk=False, dims=2):
    left = np.full((1, chunk_size[0] + chunk_size[2], dims), -1.0, dtype=np.float32)
    return {"feats": left, "is_final": is_final, "last_chunk": last_chunk}


def frames(n, dims=2):
    return np.arange(n * dims, dtype=np.float32).reshape(1, n, dims)


class PositionEncodingTest(unittest.TestCase):
    def test_position_encoding_covers_only_the_new_frames(self):
        encoder = SinusoidalPositionEncoderOnline()
        expected = encoder.forward(np.zeros((1, 1010, 4), np.float32))[:, -10:]
        with patch.object(encoder, "encode", wraps=encoder.encode) as encode:
            actual = encoder.forward(np.zeros((1, 10, 4), np.float32), start_idx=1000)

        np.testing.assert_allclose(actual, expected, rtol=1e-6)
        self.assertEqual(encode.call_args.args[0].tolist(), [list(range(1001, 1011))])


class AddOverlapChunkTest(unittest.TestCase):
    def test_zero_left_context_keeps_no_frames_on_final_chunk(self):
        chunk_size = [0, 10, 5]
        model = make_model(chunk_size)
        cache = make_cache(chunk_size, is_final=True)

        model.add_overlap_chunk(frames(10), cache)

        self.assertEqual(cache["feats"].shape[1], 0)

    def test_zero_left_and_right_context_keeps_no_frames(self):
        chunk_size = [0, 10, 0]
        model = make_model(chunk_size)
        cache = make_cache(chunk_size, is_final=False)

        model.add_overlap_chunk(frames(10), cache)

        self.assertEqual(cache["feats"].shape[1], 0)

    def test_nonzero_context_keeps_tail_frames(self):
        chunk_size = [5, 10, 5]
        model = make_model(chunk_size)

        cache = make_cache(chunk_size, is_final=False)
        overlap = model.add_overlap_chunk(frames(10), cache)
        np.testing.assert_array_equal(cache["feats"], overlap[:, -10:, :])

        cache = make_cache(chunk_size, is_final=True)
        overlap = model.add_overlap_chunk(frames(10), cache)
        np.testing.assert_array_equal(cache["feats"], overlap[:, 20 - 5 : 20, :])


class CifLookaheadTest(unittest.TestCase):
    def test_each_frame_contributes_once_across_short_packets(self):
        for chunk_size, packets in (
            ([5, 10, 5], [10, 1, 0]),  # short packet then empty final
            ([5, 10, 5], [2, 3, 1, 4]),  # multiple short packets
            ([0, 8, 4], [8, 1, 0]),
            ([5, 10, 5], [10, 10, 5]),
            ([0, 10, 0], [3, 1, 2]),
        ):
            with self.subTest(chunk_size=chunk_size, packets=packets):
                model = make_model(chunk_size)
                model.cif_threshold = 1.0
                model.tail_threshold = 0.45
                cache = make_cache(chunk_size, is_final=False, dims=1)
                # One fire per real frame makes repeated context visible as duplicate IDs.
                ids = np.arange(1, sum(packets) + 1, dtype=np.float32)
                emitted = []
                offset = 0
                for i, size in enumerate(packets):
                    cache["is_final"] = cache["last_chunk"] = i == len(packets) - 1
                    chunk = ids[offset : offset + size].reshape(1, size, 1)
                    hidden = model.add_overlap_chunk(chunk, cache)
                    alphas = (hidden[:, :, 0] > 0).astype(np.float32)
                    embeds, _ = model.cif_search(hidden, alphas, cache)
                    emitted.extend(embeds[0, :, 0])
                    offset += size
                np.testing.assert_array_equal(emitted, ids)


if __name__ == "__main__":
    unittest.main()
