"""Offline contracts plus optional real-model checks for the standalone Nano CLI."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = os.environ.get("NANO_TIMESTAMPS_CLI")
MODELS = os.environ.get("NANO_TIMESTAMPS_DIR")


class Contracts(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
    def test_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test.exe"
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            str(ROOT / "tests/test_ctc_alignment.cpp"), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)


@unittest.skipUnless(CLI or MODELS, "Set NANO_TIMESTAMPS_CLI and NANO_TIMESTAMPS_DIR for real audio")
class Recordings(unittest.TestCase):
    def setUp(self):
        self.assertTrue(CLI and MODELS)
        folder = Path(MODELS)
        self.audio = ROOT / "tests/sample.wav"
        self.cmd = [CLI, "--enc", folder / "funasr-encoder-f16.gguf", "-m", folder / "qwen3-0.6b-q8_0.gguf"]
        self.timing = ["--timestamps", folder / "timestamps/funasr-ctc-f16.gguf"]
        self.vad = ["--vad", folder / "fsmn-vad.gguf"]

    def run_cli(self, *args, error=False):
        result = subprocess.run([*self.cmd, *args], stdin=subprocess.DEVNULL, capture_output=True, timeout=180)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertIn(b"--timestamps", result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr[-500:])
        return result.stdout.decode("utf-8").strip()

    def timed(self, path, *extra):
        result = json.loads(self.run_cli("-a", path, *self.timing, *extra))
        with wave.open(str(path), "rb") as f:
            duration = f.getnframes() / f.getframerate()
        self.assertTrue(result["text"])
        self.assertEqual("".join(x["token"] for x in result["timestamps"]), result["text"])
        last = 0
        for token in result["timestamps"]:
            self.assertTrue(last <= token["start_time"] <= token["end_time"] <= duration)
            last = token["end_time"]
        return result

    def test_sample(self):
        baseline = self.run_cli("-a", self.audio)
        self.assertEqual(baseline, (ROOT / "tests/golden/nano.txt").read_text(encoding="utf-8").strip())
        aligned = self.timed(self.audio)
        self.assertEqual(aligned["text"], baseline)
        self.assertAlmostEqual(aligned["timestamps"][0]["start_time"], 1.14, delta=0.12)

    def test_offsets_survive_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "repeat.wav"
            with wave.open(str(self.audio), "rb") as f, wave.open(str(path), "wb") as out:
                out.setparams(f.getparams())
                rate = f.getframerate()
                length = f.getnframes() / rate
                speech = f.readframes(f.getnframes())
                silence = bytes(rate * f.getsampwidth() * f.getnchannels())
                out.writeframes(speech + silence * 3 + speech)
            for flags in (self.vad, ["--chunk", str(length + 1.5)]):
                with self.subTest(flags=flags):
                    stamps = self.timed(path, *flags)["timestamps"]
                    self.assertTrue(any(s["end_time"] <= length for s in stamps))
                    self.assertTrue(any(s["start_time"] >= length + 3 for s in stamps))
                    self.assertFalse(any(length + 1 < s["start_time"] < length + 2 for s in stamps))

    def test_unsupported_modes_fail_without_stdout(self):
        self.run_cli("-a", self.audio, "--srt", *self.timing, error=True)
        self.run_cli("-a", self.audio, "--timestamps", self.vad[1], error=True)

    def test_duration_limit_and_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            silence = Path(tmp) / "quiet.wav"
            with wave.open(str(silence), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(bytes(61 * 16000 * 2))
            self.run_cli("-a", silence, *self.timing, error=True)
            data = self.run_cli("-a", silence, *self.vad, *self.timing)
            self.assertEqual(json.loads(data), {"text": "", "timestamps": []})

    def test_srt_still_outputs_subtitles(self):
        srt = self.run_cli("-a", self.audio, *self.vad, "--srt")
        self.assertRegex(srt, r"^1\r?\n00:00:00,\d{3} --> ")
        self.assertIn("滨海新区", srt)


if __name__ == "__main__":
    unittest.main()
