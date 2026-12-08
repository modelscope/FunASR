"""punc_array of the realtime CT-Transformer must describe the words it emits."""

import unittest

import torch

from funasr.models.ct_transformer_streaming.model import CTTransformerStreaming
from funasr.tokenizer.char_tokenizer import CharTokenizer

PUNC_LIST = ["<unk>", "_", "，", "。", "？", "、"]
CHARS = [chr(0x4E00 + i) for i in range(60)]
TOKEN_LIST = ["<blank>", "<s>", "</s>", "<unk>"] + CHARS
PERIOD_AFTER = set(CHARS[9::10])  # every tenth character ends a sentence


def _tiny_streaming_punc_model(punc_list=PUNC_LIST):
    model = CTTransformerStreaming(
        encoder="SANMVadEncoder",
        encoder_conf={
            "input_size": 8,
            "output_size": 8,
            "attention_heads": 2,
            "linear_units": 16,
            "num_blocks": 1,
            "dropout_rate": 0.0,
            "positional_dropout_rate": 0.0,
            "attention_dropout_rate": 0.0,
            "input_layer": "pe",
            "kernel_size": 3,
            "sanm_shfit": 0,
            "padding_idx": 0,
        },
        vocab_size=len(TOKEN_LIST),
        punc_list=punc_list,
        embed_unit=8,
        att_unit=8,
        sentence_end_id=punc_list.index("。"),
    ).eval()

    def punc_forward(text, text_lengths, **kwargs):
        # Deterministic punctuation: "。" after the marked characters.
        scores = torch.zeros(1, text.shape[1], len(punc_list))
        scores[..., punc_list.index("_")] = 1.0
        for t, token_id in enumerate(text[0].tolist()):
            if TOKEN_LIST[token_id] in PERIOD_AFTER:
                scores[0, t, punc_list.index("。")] = 2.0
        return scores, None

    model.punc_forward = punc_forward
    return model


def _expected_ids(text, punc_list=PUNC_LIST, last_held_back=True):
    period, none = punc_list.index("。"), punc_list.index("_")
    ids = [period if c in PERIOD_AFTER else none for c in text]
    if last_held_back:
        ids[-1] = none
    return ids


class TestCTTransformerStreamingPuncArray(unittest.TestCase):
    def setUp(self):
        self.model = _tiny_streaming_punc_model()
        self.tokenizer = CharTokenizer(token_list=TOKEN_LIST, unk_symbol="<unk>")

    def _run(self, text, cache):
        results, _ = self.model.inference(
            [text], key=["utt"], tokenizer=self.tokenizer, cache=cache, device="cpu"
        )
        return results[0]

    def test_punc_array_covers_every_word_of_a_long_text(self):
        text = "".join(CHARS[:45])  # three mini-sentences of 20 words
        result = self._run(text, {})

        self.assertEqual(result["text"].count("。"), 4)
        self.assertEqual(result["punc_array"].tolist(), _expected_ids(text))

    def test_punc_array_excludes_words_carried_from_the_previous_call(self):
        cache = {}
        first = "".join(CHARS[:15])
        second = "".join(CHARS[15:27])
        self._run(first, cache)
        self.assertTrue(cache["pre_text"])

        result = self._run(second, cache)

        self.assertEqual(len(result["punc_array"]), len(second))
        self.assertEqual(result["punc_array"].tolist(), _expected_ids(second))

    def test_held_back_final_punctuation_uses_the_no_punctuation_id(self):
        text = "".join(CHARS[:10])  # the last word is predicted to end with "。"
        result = self._run(text, {})

        self.assertFalse(result["text"].endswith("。"))
        self.assertEqual(result["punc_array"].tolist()[-1], PUNC_LIST.index("_"))
        self.assertEqual(result["punc_array"].tolist(), _expected_ids(text))

    def test_held_back_final_punctuation_with_a_reordered_vocabulary(self):
        punc_list = ["<unk>", "，", "_", "。", "？", "、"]
        self.model = _tiny_streaming_punc_model(punc_list)
        text = "".join(CHARS[:10])
        result = self._run(text, {})

        self.assertFalse(result["text"].endswith("。"))
        self.assertEqual(result["punc_array"].tolist()[-1], punc_list.index("_"))
        self.assertEqual(result["punc_array"].tolist(), _expected_ids(text, punc_list))


if __name__ == "__main__":
    unittest.main()
