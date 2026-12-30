"""Run with PYTHONPATH=runtime/python/onnxruntime python -m unittest discover
-s tests -p test_funasr_onnx_punctuation_empty_input.py (standalone ONNX dependencies).
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from funasr_onnx.punc_bin import CT_Transformer, CT_Transformer_VadRealtime
from funasr_onnx.utils.utils import ONNXRuntimeError, TokenIDConverter, code_mix_split_words_jieba


EMPTY_TEXTS = ("", "   ", "\t\n", " \t\r\n\u3000")
PUNC_LIST = ["<unk>", "_", "，", "。", "？", "、"]


def make_model(model_class, segmenter=None):
    # Exercise real tokenization, chunking and cache handling without model downloads.
    model = model_class.__new__(model_class)
    model.seg_jieba = segmenter is not None
    model.code_mix_split_words_jieba = segmenter
    model.converter = TokenIDConverter(["<unk>", "你", "好", "世", "界", "hello", "world"])
    model.punc_list = PUNC_LIST
    model.period = PUNC_LIST.index("。")

    def infer(tokens, lengths, *masks):
        logits = np.zeros((*tokens.shape, len(PUNC_LIST)), dtype=np.float32)
        logits[:, :, PUNC_LIST.index("_")] = 1
        return [logits]

    model.infer = Mock(side_effect=infer)
    return model


class OnnxPunctuationFailureTest(unittest.TestCase):
    def test_failed_chunk_does_not_reuse_punctuation(self):
        # A period after word three leaves one word for the next chunk. Its
        # three words would fit the previous predictions if inference fails.
        logits = np.eye(len(PUNC_LIST), dtype=np.float32)[[1, 1, 3, 1]][None, ...]
        for cls in (CT_Transformer, CT_Transformer_VadRealtime):
            for first_chunk in (True, False):
                with self.subTest(model=cls.__name__, first_chunk=first_chunk):
                    model = make_model(cls)
                    error = ONNXRuntimeError("failed to run punctuation model")
                    model.infer.side_effect = [error] if first_chunk else [[logits], error]
                    params = {"cache": ["你"]}
                    args = ("你好世界你好",) if cls is CT_Transformer else ("好世界你好", params)
                    with self.assertRaises(ONNXRuntimeError) as caught:
                        model(*args, split_size=4)
                    self.assertIs(caught.exception, error)
                    self.assertEqual(params["cache"], ["你"])


class OnnxPunctuationSpacingTest(unittest.TestCase):
    """With a jieba dictionary, ASCII words keep the spacing of the input."""

    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            # Entries from the jieba_usr_dict of the ModelScope ct-punc model.
            dictionary = Path(directory) / "jieba_usr_dict"
            dictionary.write_text("202 1000000\n阿q 1000000\n", encoding="utf-8")
            cls.segmenter = staticmethod(code_mix_split_words_jieba(str(dictionary)))

    def test_ascii_spacing_follows_the_input(self):
        for text, expected in (
            ("今天是2023年12月25日", "今天是2023年12月25日。"),
            ("in 2023 we moved", "in 2023 we moved。"),
            ("call 555 1234 now", "call 555 1234 now。"),
            ("打开 mp3 mp4 文件", "打开mp3 mp4文件。"),
            ("version 3.11 of covid-19", "version 3.11 of covid-19。"),
            ("2 0 2 3 年", "2023年。"),
            ("今 天 开 会", "今天开会。"),
            ("看 阿q now", "看阿q now。"),
        ):
            with self.subTest(text=text):
                self.assertEqual(make_model(CT_Transformer, self.segmenter)(text)[0], expected)

    def test_spacing_survives_the_sentence_cache(self):
        text = " ".join(["in 2023 we call 555 1234"] * 20)
        model = make_model(CT_Transformer, self.segmenter)
        period = PUNC_LIST.index("。")

        def infer(tokens, lengths):
            # A period inside every chunk leaves the rest of its words for the next one.
            marks = np.ones(tokens.shape[1], dtype=int)
            marks[tokens.shape[1] // 2] = period
            return [np.eye(len(PUNC_LIST), dtype=np.float32)[marks][None, ...]]

        model.infer = infer
        result, marks = model(text)
        self.assertEqual(len(marks), len(self.segmenter(text)))
        self.assertGreater(result.count("。"), 2)
        self.assertEqual(result.replace("。", "").replace(" ", ""), text.replace(" ", ""))
        self.assertNotIn("202 3", result)
        self.assertNotIn("5551234", result)


class OnnxPunctuationEmptyInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            dictionary = Path(directory) / "jieba_usr_dict"
            dictionary.write_text("你好 100\n世界 100\n", encoding="utf-8")
            cls.segmenter = staticmethod(code_mix_split_words_jieba(str(dictionary)))

    def test_offline_empty_skips_inference(self):
        for segmenter in (None, self.segmenter):
            model = make_model(CT_Transformer, segmenter)
            for text in EMPTY_TEXTS:
                with self.subTest(jieba=segmenter is not None, text=text):
                    self.assertEqual(model(text), ("", []))
                    model.infer.assert_not_called()

    def test_offline_nonempty_around_empty(self):
        for segmenter in (None, self.segmenter):
            for text, expected in (("你好", "你好。"), ("hello world", "hello world。")):
                with self.subTest(jieba=segmenter is not None, text=text):
                    model = make_model(CT_Transformer, segmenter)
                    before = model(text)
                    self.assertEqual(before[0], expected)
                    self.assertEqual(before[1][-1], model.period)
                    for empty in EMPTY_TEXTS:
                        self.assertEqual(model(empty), ("", []))
                    self.assertEqual(model(text), before)
                    self.assertEqual(model.infer.call_count, 2)

    def test_streaming_empty_preserves_cache(self):
        for initial_cache in (None, [], ["你", "好"], ["hello", " world"]):
            with self.subTest(cache=initial_cache):
                model = make_model(CT_Transformer_VadRealtime)
                params = {"cache": initial_cache}
                expected = None if initial_cache is None else initial_cache.copy()
                for text in EMPTY_TEXTS * 2:
                    result = model(text, params)
                    self.assertEqual(result, ("", [], expected or []))
                    self.assertIs(params["cache"], initial_cache)
                    self.assertEqual(params["cache"], expected)
                    if initial_cache is not None:
                        self.assertIs(result[2], initial_cache)
                model.infer.assert_not_called()

    def test_streaming_continuity_across_empty_chunks(self):
        for chunks in (("你好", "世界"), ("hello", "world"), ("你好 hello", "world 世界")):
            for split_size in (2, 20):
                with self.subTest(chunks=chunks, split_size=split_size):
                    model = make_model(CT_Transformer_VadRealtime)
                    reference = make_model(CT_Transformer_VadRealtime)
                    params, reference_params = {"cache": []}, {"cache": []}
                    for chunk in chunks:
                        for empty in EMPTY_TEXTS:
                            cache = params["cache"]
                            calls = model.infer.call_count
                            self.assertEqual(model(empty, params), ("", [], cache))
                            self.assertIs(params["cache"], cache)
                            self.assertEqual(model.infer.call_count, calls)
                        self.assertEqual(
                            model(chunk, params, split_size=split_size),
                            reference(chunk, reference_params, split_size=split_size),
                        )
                        self.assertEqual(params, reference_params)
                    self.assertEqual(model.infer.call_count, reference.infer.call_count)
                    for actual, expected in zip(
                        model.infer.call_args_list, reference.infer.call_args_list
                    ):
                        for actual_arg, expected_arg in zip(actual.args, expected.args):
                            np.testing.assert_array_equal(actual_arg, expected_arg)

    def test_streaming_punctuation_only_describes_new_words(self):
        model = make_model(CT_Transformer_VadRealtime)
        params = {"cache": []}
        model("你好", params)
        self.assertEqual(params["cache"], ["你", "好"])

        # The cached 好 gains a comma. The final question mark is held back.
        labels = ["_", "，", "。", "？"]
        logits = np.eye(len(PUNC_LIST), dtype=np.float32)[[PUNC_LIST.index(p) for p in labels]]
        model.infer.side_effect = [[logits[None, ...]]]
        text, punctuation, cache = model("世界", params)
        self.assertEqual(text, "，世。界")
        self.assertEqual(punctuation, ["。", "_"])
        self.assertEqual(cache, ["界"])

    def test_streaming_requires_cache_key_even_for_empty_text(self):
        model = make_model(CT_Transformer_VadRealtime)
        with self.assertRaises(AssertionError):
            model("", {})
        model.infer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
