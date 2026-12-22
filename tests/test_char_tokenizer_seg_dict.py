"""Whitespace handling in CharTokenizer segmentation dictionaries and input text."""

import os
import tempfile
import unittest

from funasr.tokenizer.char_tokenizer import CharTokenizer, load_seg_dict


class CharTokenizerSegDictTest(unittest.TestCase):
    def test_blank_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "seg_dict")
            with open(path, "w", encoding="utf-8") as f:
                f.write("你 你\n\n好 好\n   \nhello he@@ llo\n\n")
            self.assertEqual(load_seg_dict(path), {"你": "你", "好": "好", "hello": "he@@ llo"})
            tokenizer = CharTokenizer(seg_dict=path)
            self.assertEqual(tokenizer.text2tokens("你好 hello"), ["你", "好", "he@@", "llo"])

    def test_input_whitespace_does_not_add_unknown_tokens(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "seg_dict")
            with open(path, "w", encoding="utf-8") as f:
                f.write("你 你\nhello he@@ llo\n")
            tokenizer = CharTokenizer(seg_dict=path)
            for text in ("你  hello", "你\thello"):
                with self.subTest(text=text):
                    self.assertEqual(tokenizer.text2tokens(text), ["你", "he@@", "llo"])
            self.assertEqual(tokenizer.text2tokens(" \t "), [])
            self.assertEqual(tokenizer.text2tokens("你  z"), ["你", "<unk>"])


if __name__ == "__main__":
    unittest.main()
