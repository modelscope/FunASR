import importlib.util
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
POSTPROCESS_UTILS = (
    "funasr/utils/postprocess_utils.py",
    "runtime/python/onnxruntime/funasr_onnx/utils/postprocess_utils.py",
    "runtime/python/libtorch/funasr_torch/utils/postprocess_utils.py",
)


def _load_postprocess_module(relative_path):
    spec = importlib.util.spec_from_file_location(
        relative_path.replace("/", "_").replace(".py", ""), REPO_ROOT / relative_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_sentence_postprocess(relative_path):
    return _load_postprocess_module(relative_path).sentence_postprocess


class MixedTokenTest(unittest.TestCase):
    def test_explicit_spaces_do_not_shift_word_timestamps(self):
        for path in POSTPROCESS_UTILS:
            postprocess = _load_sentence_postprocess(path)
            for tokens, words, spans in (
                (["hello", " ", "world"], ["hello", "world"], [[0, 10], [20, 30]]),
                ([" ", "你", " ", "好"], ["你", "好"], [[10, 20], [30, 40]]),
                (["<s>", " ", "a", "b", " "], ["AB"], [[20, 40]]),
                (["hel@@", " ", "wor@@", "ld"], ["hel", "world"], [[0, 10], [20, 40]]),
            ):
                with self.subTest(path=path, tokens=tokens):
                    timestamps = [[10 * i, 10 * (i + 1)] for i in range(len(tokens))]
                    _, actual_spans, actual_words = postprocess(tokens, timestamps)
                    self.assertEqual(actual_words, words)
                    self.assertEqual(actual_spans, spans)
                    self.assertEqual(postprocess(tokens)[1], words)

    def test_classification_checks_every_character(self):
        for path in POSTPROCESS_UTILS:
            module = _load_postprocess_module(path)
            for token in ("中a", "a中", "3D", "中a文", "", " ", "<s>"):
                with self.subTest(path=path, token=token):
                    self.assertFalse(module.isAllChinese([token]))
                    self.assertFalse(module.isAllAlpha([token]))
            self.assertTrue(module.isAllChinese(["中文", "19"]))
            self.assertTrue(module.isAllAlpha(["don't", "stop"]))

    def test_word_boundaries_depend_on_the_adjacent_letters(self):
        for path in POSTPROCESS_UTILS:
            postprocess = _load_sentence_postprocess(path)
            for tokens, expected in (
                (["hello", "world中"], "hello world中"),
                (["中hello", "world"], "中hello world"),
                (["hello", "中world"], "hello中world"),
                (["hello", "world中", "name"], "hello world中name"),
                (["AI模型", "中文"], "AI模型中文"),
                (["don't", "stop", "。"], "don't stop。"),
            ):
                with self.subTest(path=path, tokens=tokens):
                    self.assertEqual(postprocess(tokens), (expected, tokens))

    def test_mixed_subwords_keep_text_and_original_time_ranges(self):
        for path in POSTPROCESS_UTILS:
            postprocess = _load_sentence_postprocess(path)
            for tokens, words, spans in (
                (["中", "3D@@", "打印"], ["中", "3D", "打印"], [[0, 10], [10, 20], [20, 30]]),
                (["3D@@", "模@@"], ["3D模"], [[0, 20]]),
                (["<unk>", "中A@@", "文"], ["中A", "文"], [[10, 20], [20, 30]]),
                (["3@@", "4"], ["3", "4"], [[0, 10], [10, 20]]),
            ):
                with self.subTest(path=path, tokens=tokens):
                    times = [[i * 10, i * 10 + 10] for i in range(len(tokens))]
                    self.assertEqual(postprocess(tokens), ("".join(words), words))
                    self.assertEqual(postprocess(tokens, times), (" ".join(words), spans, words))


class SentencePostprocessTimestampTest(unittest.TestCase):
    def assert_timestamps(self, tokens, expected_words, expected_timestamps):
        timestamps = [[i * 100, (i + 1) * 100] for i in range(len(tokens))]
        for path in POSTPROCESS_UTILS:
            with self.subTest(path=path):
                _, result_timestamps, words = _load_sentence_postprocess(path)(
                    tokens, timestamps
                )
                self.assertEqual(words, expected_words)
                self.assertEqual(result_timestamps, expected_timestamps)

    def test_chinese_words_keep_their_timestamps_after_unk(self):
        self.assert_timestamps(
            ["你", "<unk>", "好", "吗"],
            ["你", "好", "吗"],
            [[0, 100], [200, 300], [300, 400]],
        )

    def test_english_words_keep_their_timestamps_after_unk(self):
        self.assert_timestamps(
            ["hello", "<unk>", "wor@@", "ld"],
            ["hello", "world"],
            [[0, 100], [200, 400]],
        )

    def test_mixed_words_keep_their_timestamps_after_unk(self):
        self.assert_timestamps(
            ["你", "<unk>", "hello", "好"],
            ["你", "hello", "好"],
            [[0, 100], [200, 300], [300, 400]],
        )

    def test_tokens_without_a_timestamp_at_the_end_are_ignored(self):
        for path in POSTPROCESS_UTILS:
            with self.subTest(path=path):
                _, timestamps, words = _load_sentence_postprocess(path)(
                    ["你", "好", "</s>"], [[0, 100], [100, 200]]
                )
                self.assertEqual(words, ["你", "好"])
                self.assertEqual(timestamps, [[0, 100], [100, 200]])

    def test_missing_retained_token_timestamp_is_rejected(self):
        cases = (
            (["你", "<unk>", "好", "吗"], ["你", "好", "吗"]),
            (["hello", "<unk>", "there", "big", "world"], ["hello", "there", "big", "world"]),
            (["你", "<unk>", "hello", "好", "world"], ["你", "hello", "好", "world"]),
        )
        for path in POSTPROCESS_UTILS:
            for tokens, expected_words in cases:
                with self.subTest(path=path, tokens=tokens):
                    timestamps = [[i * 100, (i + 1) * 100] for i in range(len(tokens) - 1)]
                    with self.assertRaisesRegex(ValueError, "missing a retained token"):
                        _load_sentence_postprocess(path)(tokens, timestamps)

    def test_missing_timestamp_without_filtered_tokens_is_rejected(self):
        for path in POSTPROCESS_UTILS:
            for tokens, timestamps in ((["你"], []), (["你", "好"], [[0, 100]])):
                with self.subTest(path=path, tokens=tokens):
                    with self.assertRaisesRegex(ValueError, "missing a retained token"):
                        _load_sentence_postprocess(path)(tokens, timestamps)

    def test_filtered_only_tokens_need_no_timestamps(self):
        for path in POSTPROCESS_UTILS:
            with self.subTest(path=path):
                self.assertEqual(
                    _load_sentence_postprocess(path)(["<s>", "<unk>", "</s>"], []),
                    ("", [], []),
                )

    def test_trailing_bpe_piece_is_kept(self):
        # a streaming chunk can end inside a word, e.g. ["hello", "wor@@"]
        for path in POSTPROCESS_UTILS:
            for tokens, expected in (
                (["hello", "wor@@"], ("hello wor", ["hello", "wor"])),
                (["你", "好", "wor@@"], ("你好wor", ["你", "好", "wor"])),
            ):
                with self.subTest(path=path, tokens=tokens):
                    self.assertEqual(_load_sentence_postprocess(path)(tokens), expected)

    def test_trailing_one_letter_piece_is_not_a_spelled_letter(self):
        for path in POSTPROCESS_UTILS:
            with self.subTest(path=path):
                postprocess = _load_sentence_postprocess(path)
                self.assertEqual(postprocess(["i", "w@@"]), ("i w", ["i", "w"]))
                self.assertEqual(
                    postprocess(["i", "w@@"], [[0, 100], [100, 200]]),
                    ("i w", [[0, 100], [100, 200]], ["i", "w"]),
                )

    def test_trailing_bpe_piece_keeps_its_timestamp(self):
        self.assert_timestamps(
            ["hello", "wor@@", "l@@"],
            ["hello", "worl"],
            [[0, 100], [100, 300]],
        )

    def test_open_bpe_piece_keeps_its_place_before_a_token_that_cannot_continue_it(self):
        for tokens, words, timestamps in (
            (["hel@@", "你"], ["hel", "你"], [[0, 100], [100, 200]]),
            (["hel@@", "l@@", "你"], ["hell", "你"], [[0, 200], [200, 300]]),
            (
                ["hel@@", "你", "wor@@"],
                ["hel", "你", "wor"],
                [[0, 100], [100, 200], [200, 300]],
            ),
            (
                ["hel@@", "你", "wor@@", "ld"],
                ["hel", "你", "world"],
                [[0, 100], [100, 200], [200, 400]],
            ),
            (["hel@@", "%"], ["hel", "%"], [[0, 100], [100, 200]]),
        ):
            self.assert_timestamps(tokens, words, timestamps)
            for path in POSTPROCESS_UTILS:
                with self.subTest(path=path, tokens=tokens):
                    self.assertEqual(
                        _load_sentence_postprocess(path)(tokens), ("".join(words), words)
                    )

    def test_untimed_transcription_still_accepts_filtered_tokens(self):
        for path in POSTPROCESS_UTILS:
            with self.subTest(path=path):
                self.assertEqual(
                    _load_sentence_postprocess(path)(["你", "<unk>", "好"]),
                    ("你好", ["你", "好"]),
                )

    def test_spelled_out_letters_are_one_word_with_one_timestamp(self):
        self.assert_timestamps(
            ["我", "用", "a", "i", "写", "代", "码"],
            ["我", "用", "AI", "写", "代", "码"],
            [[0, 100], [100, 200], [200, 400], [400, 500], [500, 600], [600, 700]],
        )
        self.assert_timestamps(
            ["i", "b", "m", "is", "here"],
            ["IBM", "is", "here"],
            [[0, 300], [300, 400], [400, 500]],
        )

    def test_spelled_out_letters_are_one_word_without_timestamps(self):
        for path in POSTPROCESS_UTILS:
            with self.subTest(path=path):
                self.assertEqual(
                    _load_sentence_postprocess(path)(["看", "c", "c", "t", "v", "新", "闻"]),
                    ("看CCTV新闻", ["看", "CCTV", "新", "闻"]),
                )

    def test_symbol_tokens_keep_their_own_timestamp(self):
        self.assert_timestamps(
            ["价", "格", "是", "3", ".", "5", "元", "好"],
            ["价", "格", "是", "3", ".", "5", "元", "好"],
            [[i * 100, (i + 1) * 100] for i in range(8)],
        )
        self.assert_timestamps(
            ["ok", ".", "好"],
            ["ok", ".", "好"],
            [[0, 100], [100, 200], [200, 300]],
        )
        self.assert_timestamps(
            ["x", "y", ".", "好"],
            ["XY", ".", "好"],
            [[0, 200], [200, 300], [300, 400]],
        )

    def test_spelled_out_letters_after_a_symbol_token_keep_their_timestamp(self):
        self.assert_timestamps(
            [".", "x", "y"],
            [".", "XY"],
            [[0, 100], [100, 300]],
        )

    def test_symbol_tokens_are_accepted_without_timestamps(self):
        for path in POSTPROCESS_UTILS:
            with self.subTest(path=path):
                self.assertEqual(
                    _load_sentence_postprocess(path)(["价", "格", "3", ".", "5", "元"]),
                    ("价格3.5元", ["价", "格", "3", ".", "5", "元"]),
                )


class SentencePostprocessChunkTest(unittest.TestCase):
    def test_joined_chunks_read_like_the_whole_text(self):
        for tokens, text in (
            (["he", "tri@@", "ed", "to", "think"], "he tried to think"),
            (["bo@@", "y", "a", "day"], "boy a day"),
            (["i", "w@@", "on@@", "der"], "i wonder"),
            (["the", "<unk>", "boy", "</s>", "ran"], "the boy ran"),
            (["开", "放", "wi@@", "fi", "时", "间"], "开放wifi时间"),
            (["on", "9", "days", "a", "week"], "on9days a week"),
        ):
            for path in POSTPROCESS_UTILS[:2]:  # funasr_torch has no streaming model
                module = _load_postprocess_module(path)
                self.assertEqual(module.sentence_postprocess(tokens)[0], text)
                for size in (1, 2, 3):
                    with self.subTest(path=path, tokens=tokens, size=size):
                        cache = {}
                        chunks = [tokens[i : i + size] for i in range(0, len(tokens), size)]
                        texts = [module.sentence_postprocess_chunk(c, cache)[0] for c in chunks]
                        self.assertEqual("".join(texts), text)

    def test_chunk_without_tokens_keeps_the_next_space(self):
        for path in POSTPROCESS_UTILS[:2]:
            with self.subTest(path=path):
                postprocess = _load_postprocess_module(path).sentence_postprocess_chunk
                cache = {}
                texts = [postprocess(c, cache)[0] for c in ([], ["boy"], [], ["<unk>"], ["and"])]
                self.assertEqual(texts, ["", "boy", "", "", " and"])


if __name__ == "__main__":
    unittest.main()
