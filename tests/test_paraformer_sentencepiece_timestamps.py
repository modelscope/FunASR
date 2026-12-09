"""Paraformer timestamps with a SentencePiece tokenizer, as used by paraformer-en."""

import importlib
import unittest
from unittest.mock import MagicMock, patch

import torch

from funasr.utils import postprocess_utils

PIECES = ["▁he", "▁tri", "ed", "▁to"]
PIECE_TIMESTAMPS = [[100, 300], [300, 420], [420, 560], [560, 700]]
WORD_TIMESTAMPS = [[100, 300], [300, 560], [560, 700]]


class _SentencePieceTokenizer:
    """Stands in for SentencepiecesTokenizer; the models check for its bpemodel attribute."""

    bpemodel = "bpe.model"

    def ids2tokens(self, token_ids):
        return PIECES[: len(token_ids)]

    def tokens2text(self, tokens):
        return "".join(tokens).replace("▁", " ").strip()


def _make_model(module, class_name):
    model_class = getattr(module, class_name)
    model = model_class.__new__(model_class)
    torch.nn.Module.__init__(model)
    model.beam_search = None
    model.ctc = None
    model.sos = 1
    model.eos = 2
    model.blank_id = 0
    model.encode = MagicMock(return_value=(torch.zeros((1, 8, 2)), torch.tensor([8])))
    model.calc_predictor = MagicMock(
        return_value=(
            torch.zeros((1, 4, 2)),
            torch.tensor([4.0]),
            torch.ones((1, 8)),
            torch.ones((1, 8)),
        )
    )
    # one decoder step per piece, each picking a token id that is not sos, eos or blank
    decoder_out = torch.zeros((1, 4, 7))
    for step in range(4):
        decoder_out[0, step, 3 + step] = 1.0
    model.cal_decoder_with_predictor = MagicMock(return_value=(decoder_out, torch.tensor([4])))
    return model


class TestSentencePieceWordTimestamps(unittest.TestCase):
    def test_pieces_merge_into_words(self):
        self.assertEqual(
            postprocess_utils.sentencepiece_word_timestamps(PIECES, PIECE_TIMESTAMPS),
            WORD_TIMESTAMPS,
        )

    def test_bare_marker_starts_the_next_word(self):
        self.assertEqual(
            postprocess_utils.sentencepiece_word_timestamps(
                ["▁he", "▁", "X", "s"], [[0, 10], [10, 20], [20, 30], [30, 40]]
            ),
            [[0, 10], [20, 40]],
        )

    def test_unk_is_a_word_of_its_own(self):
        # DecodePieces gives "he ⁇ ed", three words
        self.assertEqual(
            postprocess_utils.sentencepiece_word_timestamps(
                ["\u2581he", "<unk>", "ed"], [[0, 10], [10, 20], [20, 30]]
            ),
            [[0, 10], [10, 20], [20, 30]],
        )

    def test_decoded_text_splits_at_spaces(self):
        # without a token list, ids2tokens returns decoded text and the timestamps are per character
        self.assertEqual(
            postprocess_utils.sentencepiece_word_timestamps(
                "he to", [[i * 10, i * 10 + 10] for i in range(5)]
            ),
            [[0, 20], [30, 50]],
        )

    def test_inference_returns_one_timestamp_per_word(self):
        cases = (
            ("funasr.models.paraformer.model", "Paraformer", {"output_timestamp": True}),
            ("funasr.models.e_paraformer.model", "EParaformer", {"pred_timestamp": True}),
        )
        for module_name, class_name, timestamp_kwargs in cases:
            with self.subTest(model=class_name):
                module = importlib.import_module(module_name)
                with patch.object(
                    module,
                    "ts_prediction_lfr6_standard",
                    return_value=("", [list(ts) for ts in PIECE_TIMESTAMPS]),
                ):
                    results, _ = _make_model(module, class_name).inference(
                        torch.zeros((1, 8, 2)),
                        data_lengths=torch.tensor([[8]]),
                        key=["utt"],
                        tokenizer=_SentencePieceTokenizer(),
                        frontend=None,
                        device="cpu",
                        data_type="fbank",
                        **timestamp_kwargs,
                    )
                self.assertEqual(results[0]["text"], "he tried to")
                self.assertEqual(results[0]["timestamp"], WORD_TIMESTAMPS)


if __name__ == "__main__":
    unittest.main()
