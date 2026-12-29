"""Run after installing the plugin. These tests never load model weights."""

import io
import unittest
import wave
from unittest.mock import patch

import markitdown_funasr as plugin
from markitdown import MarkItDown, ResourceLimitExceeded, StreamInfo


def recording():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((2, 2, 8000, 0, "NONE", "NONE"))
        wav.writeframes(bytes(8000 * 4))
    stream.seek(0)
    return stream


class PluginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = MarkItDown(enable_plugins=True)

    def setUp(self):
        fallback = patch(
            "markitdown.converters._audio_converter.AudioConverter.convert"
        )
        self.online = fallback.start()
        self.addCleanup(fallback.stop)
        self.addCleanup(self.online.assert_not_called)

    def convert(self, stream):
        return self.reader.convert_stream(
            stream, stream_info=StreamInfo(extension=".WAV")
        ).markdown

    def test_discovery_and_real_resampling(self):
        segments = [
            {"start": 250, "text": "<|zh|><|Speech|>你好"},
            {"start": 62100, "text": "Hello"},
        ]
        with patch.object(
            plugin, "_transcribe", return_value=[{"sentence_info": segments}]
        ) as transcribe:
            result = self.convert(recording())
        self.assertEqual(
            result, "### Audio Transcript\n\n**00:00** 你好\n\n**01:02** Hello"
        )
        samples = transcribe.call_args.args[0]
        self.assertEqual(samples.shape, (16000,))
        self.assertEqual(str(samples.dtype), "float32")

    def test_silence(self):
        with patch.object(plugin, "_transcribe", return_value=[]):
            self.assertIn("[No speech detected]", self.convert(recording()))

    def test_bad_media(self):
        with self.assertLogs(plugin.__name__, "ERROR"):
            self.assertIn(
                "Local transcription failed", self.convert(io.BytesIO(b"broken"))
            )

    def test_no_online_fallback_on_model_failure(self):
        with (
            patch.object(
                plugin, "_transcribe", side_effect=RuntimeError("missing model")
            ),
            self.assertLogs(plugin.__name__, "ERROR"),
        ):
            self.assertIn("Local transcription failed", self.convert(recording()))

    def test_duration_limit(self):
        with (
            patch.object(plugin, "_MAX_SECONDS", 0),
            self.assertRaises(ResourceLimitExceeded),
        ):
            self.convert(recording())

    def test_media_types(self):
        converter = plugin.SenseVoiceConverter()
        for ext in [".MP3", ".wav", ".M4A", ".mp4", ".FLAC"]:
            self.assertTrue(converter.accepts(None, StreamInfo(extension=ext)))
        self.assertTrue(
            converter.accepts(None, StreamInfo(mimetype="Audio/MPEG; charset=binary"))
        )
        self.assertFalse(converter.accepts(None, StreamInfo(extension=".pdf")))

    def test_other_converters_still_run(self):
        self.assertEqual(
            self.reader.convert_stream(
                io.BytesIO(b"notes"), stream_info=StreamInfo(extension=".txt")
            ).markdown,
            "notes",
        )


if __name__ == "__main__":
    unittest.main()
