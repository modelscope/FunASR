"""Exercise the installed plugin without model weights or an audio device."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import speech_recognition as sr
from speech_recognition.exceptions import SetupError, UnknownValueError
from speech_recognition.experimental.plugins import load_recognizer_plugins


class PluginTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recognizer = sr.Recognizer()
        cls.audio = sr.AudioData(b"\x00\x80\x00\x00\xff\x7f", 16000, 2)
        load_recognizer_plugins()
        assert "funasr" not in sys.modules and "torch" not in sys.modules

    def setUp(self):
        import funasr_recognizer

        funasr_recognizer._model.cache_clear()
        self.load = Mock()
        self.generate = self.load.return_value.generate
        self.generate.return_value = [
            {"text": "<|zh|><|NEUTRAL|><|Speech|><|withitn|>你好。"}
        ]
        modules = patch.dict(sys.modules, funasr=SimpleNamespace(AutoModel=self.load))
        modules.start()
        self.addCleanup(modules.stop)

    def test_pcm_and_repeated_calls(self):
        self.assertEqual(self.recognizer.recognize_funasr(self.audio), "你好。")
        sr.Recognizer().recognize_funasr(self.audio, language="yue", use_itn=False)
        self.load.assert_called_once_with(
            model="iic/SenseVoiceSmall", device="cpu", disable_update=True
        )
        first, second = (call.kwargs for call in self.generate.call_args_list)
        self.assertEqual(first["input"].dtype, np.float32)
        np.testing.assert_array_equal(first["input"], [-1, 0, 32767 / 32768])
        self.assertEqual(first["language"], "auto")
        self.assertTrue(first["use_itn"])
        self.assertIsNot(first["cache"], second["cache"])
        self.assertEqual(second["language"], "yue")
        self.assertFalse(second["use_itn"])

    def test_8khz_unsigned_pcm_and_model_selection(self):
        audio = sr.AudioData(b"\x80" * 8000, 8000, 1)
        self.recognizer.recognize_funasr(audio, model="/models/sv", device="cuda:0")
        self.load.assert_called_once_with(
            model="/models/sv", device="cuda:0", disable_update=True
        )
        samples = self.generate.call_args.kwargs["input"]
        self.assertLessEqual(abs(len(samples) - 16000), 1)
        self.assertFalse(samples.any())
        self.recognizer.recognize_funasr(self.audio)
        self.assertEqual(self.load.call_count, 2)

    def test_empty_audio_and_empty_results(self):
        with self.assertRaises(UnknownValueError):
            self.recognizer.recognize_funasr(sr.AudioData(b"", 16000, 2))
        self.load.assert_not_called()
        for result in ([], [{"text": ""}], [{"text": "<|nospeech|><|Silence|>"}]):
            self.generate.return_value = result
            with self.assertRaises(UnknownValueError):
                self.recognizer.recognize_funasr(self.audio)

    def test_invalid_language(self):
        with self.assertRaisesRegex(ValueError, "language"):
            self.recognizer.recognize_funasr(self.audio, language="unknown")
        self.load.assert_not_called()

    def test_missing_runtime_can_be_retried(self):
        with patch.dict(sys.modules, funasr=None), self.assertRaises(SetupError):
            self.recognizer.recognize_funasr(self.audio)
        self.assertEqual(self.recognizer.recognize_funasr(self.audio), "你好。")

    def test_existing_method_is_never_replaced(self):
        load_recognizer_plugins()
        self.assertEqual(self.recognizer.recognize_funasr(self.audio), "你好。")


if __name__ == "__main__":
    unittest.main()
