"""Run the VAD demos against the installed wrapper without downloading weights."""

import contextlib
import importlib.util
import io
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

if importlib.util.find_spec("funasr_onnx") is None:
    raise unittest.SkipTest("Install the standalone funasr-onnx distribution first.")

import soundfile as sf

import funasr_onnx

DEMOS = Path(__file__).resolve().parents[1] / "runtime" / "python" / "onnxruntime"


class VadExamplesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name in ("model_quant.onnx", "config.yaml", "am.mvn"):
            (self.folder / name).touch()
        self.wav = self.folder / "asr_example.wav"
        sf.write(self.wav, np.full(1601, 0.25), 16000)

    def run_demo(self, mode, *args):
        path = DEMOS / f"demo_vad_{mode}.py"
        with patch.object(sys, "path", [str(DEMOS), *sys.path]), patch.object(
            sys, "argv", [str(path), *map(str, args)]
        ), contextlib.redirect_stdout(io.StringIO()) as out:
            runpy.run_path(str(path), run_name="__main__")
        return out.getvalue()

    def test_download_and_offline_output(self):
        hub = Mock()
        hub.snapshot_download.return_value = str(self.folder)
        with patch.dict(sys.modules, huggingface_hub=hub), patch.object(funasr_onnx, "Fsmn_vad") as vad:
            vad.return_value.side_effect = [[[]], [[[10, 80]]]]
            self.assertEqual(self.run_demo("offline"), "[[[10, 80]]]\n")
            hub.snapshot_download.assert_called_once_with(
                repo_id="funasr/fsmn-vad-onnx",
                allow_patterns=["model_quant.onnx", "config.yaml", "am.mvn", "asr_example.wav"],
            )
            vad.assert_called_once_with(str(self.folder), quantize=True)
            control, audio = vad.return_value.call_args_list
            self.assertEqual(len(control.args[0]), 32000)
            self.assertFalse(control.args[0].any())
            self.assertEqual(audio.args[0].dtype, np.float32)
            self.assertEqual(len(audio.args[0]), 1601)

    def test_invalid_silence_detection_stops_before_processing_the_recording(self):
        for failure in (ValueError("math domain error"), [[[0, 1980]]]):
            with self.subTest(failure=failure), patch.object(funasr_onnx, "Fsmn_vad") as vad:
                vad.return_value.side_effect = [failure]
                with self.assertRaisesRegex(RuntimeError, "pip install -U onnxruntime"):
                    self.run_demo("offline", "--model-dir", self.folder)
                self.assertEqual(vad.return_value.call_count, 1)

    def test_other_errors_propagate(self):
        with patch.object(funasr_onnx, "Fsmn_vad") as vad:
            vad.return_value.side_effect = [[[]], ValueError("unexpected input shape")]
            with self.assertRaisesRegex(ValueError, "unexpected input shape"):
                self.run_demo("offline", "--model-dir", self.folder)

    def test_stream_includes_the_last_sample(self):
        wav = self.wav.rename(self.folder / "local sample.wav")
        calls = []

        def infer(audio_in, param_dict):
            calls.append((len(audio_in), param_dict["is_final"], param_dict))
            return [[[10, -1]]] if len(calls) == 1 else [[[-1, 100]]]

        with patch.dict(sys.modules, huggingface_hub=None), patch.object(funasr_onnx, "Fsmn_vad_online") as vad:
            vad.return_value.side_effect = infer
            out = self.run_demo("online", "--model-dir", self.folder, "--audio", wav)
            vad.assert_called_once_with(str(self.folder), quantize=True)
            self.assertEqual(out, "[[10, -1]]\n[[-1, 100]]\n")
            self.assertEqual([call[:2] for call in calls], [(1600, False), (1, True)])
            self.assertIs(calls[0][2], calls[1][2])

    def test_invalid_audio_never_starts_inference(self):
        for frames, rate in ((np.zeros(0), 16000), (np.zeros((400, 2)), 16000), (np.zeros(400), 8000)):
            sf.write(self.wav, frames, rate)
            with self.subTest(shape=frames.shape, rate=rate), patch.object(funasr_onnx, "Fsmn_vad") as vad:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.run_demo("offline", "--model-dir", self.folder)
                vad.assert_not_called()


if __name__ == "__main__":
    unittest.main()

