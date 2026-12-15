"""Exercise keyed recording preparation through its public CLI."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


SCRIPT = Path(__file__).with_name("prepare_scp.py")


@unittest.skipUnless(os.environ.get("JEV_SOURCE"), "Set JEV_SOURCE to the SDK checkout")
class PrepareScpTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.audio = self.inputs / "my clip.wav"
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(b"\0\0" * 2560)
        self.scp = self.write("wav.scp", "b my clip.wav\na my clip.wav\n")
        self.targets = self.write("labels.txt", "a 海浪 声\nb 01\n")
        self.template = self.write("request.json", json.dumps({
            "task": "choice", "question": "What sound is in audio_0?",
            "question_id": "sound", "criteria": {"海浪 声": None, "01": "A bell"},
        }))
        self.output = self.root / "manifests" / "train.jsonl"

    def write(self, name, text):
        path = self.inputs / name
        path.write_text(text, encoding="utf-8")
        return path

    def run_cli(self, *args):
        return subprocess.run([
            sys.executable, str(SCRIPT), "--jev-source", os.environ["JEV_SOURCE"],
            "--targets", str(self.targets), "--request", str(self.template),
            "--split", "train", "--output", str(self.output), *map(str, args),
        ], cwd=self.root, capture_output=True, text=True)

    def rows(self):
        return [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]

    def test_preserves_ids_descriptions_paths_and_string_labels(self):
        result = self.run_cli("--wav-scp", self.scp)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = self.rows()
        self.assertNotIn("provenance", rows[0])
        self.assertEqual([(r["id"], r["target"]) for r in rows], [("b", "01"), ("a", "海浪 声")])
        request = rows[0]["request"]
        self.assertEqual(list(request["criteria"].items()), [("海浪 声", None), ("01", "A bell")])
        self.assertEqual(request["question_id"], "sound")
        self.assertFalse(Path(request["audio"][0]).is_absolute())
        self.assertEqual((self.output.parent / request["audio"][0]).resolve(), self.audio.resolve())
        before = self.output.read_bytes()
        self.assertNotEqual(self.run_cli("--wav-scp", self.scp).returncode, 0)
        self.assertEqual(self.output.read_bytes(), before)

    def test_utt2spk_joins_by_id_and_preserves_spelling(self):
        speakers = self.write("utt2spk", "\ufeffa 甲\nb 001\n")
        result = self.run_cli("--wav-scp", self.scp, "--utt2spk", speakers)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([(r["id"], r["provenance"]) for r in self.rows()],
                         [("b", {"speaker_id": "001"}), ("a", {"speaker_id": "甲"})])

    def test_paired_speakers_follow_attachment_order(self):
        self.write("request.json", json.dumps({"task": "noul", "question": "Same speaker?",
                                              "audio_roles": ["reference", "comparison"]}))
        self.write("labels.txt", "a 1\nb 0\n")
        first = self.write("reference.utt2spk", "a 03\nb 01\n")
        other = self.write("comparison.utt2spk", "b 02\na 03\n")
        result = self.run_cli("--wav-scp", self.scp, self.scp, "--utt2spk", first, other)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([r["provenance"]["speaker_id"] for r in self.rows()],
                         [["01", "02"], ["03", "03"]])

    def test_reject_bad_speaker_indexes_before_fetching_audio(self):
        self.write("wav.scp", "a https://example.invalid/a.wav\nb b.wav\n")
        for text, message in [("a A\n", "mismatched IDs"), ("a A\nb B\nc C\n", "mismatched IDs"),
                              ("a A\nb B\nb C\n", "duplicate ID"), ("a A\nb B C\n", "speaker ID"),
                              ("a A\nb \n", "expected an ID")]:
            with self.subTest(text=text):
                speakers = self.write("utt2spk", text)
                result = self.run_cli("--wav-scp", self.scp, "--utt2spk", speakers)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse(self.output.exists())
        result = self.run_cli("--wav-scp", self.scp, self.scp, "--utt2spk", speakers)
        self.assertIn("one index per", result.stderr)
        self.assertFalse(self.output.exists())

    def test_pair_joins_by_id_and_accepts_fractional_targets(self):
        second = self.inputs / "other.wav"
        second.write_bytes(self.audio.read_bytes())
        comparison = self.write("comparison.scp", "a my clip.wav\nb other.wav\n")
        self.write("labels.txt", "a 0\nb 0.625\n")
        self.write("request.json", json.dumps({
            "task": "noul", "question": "Is audio_0 the same speaker as audio_1?",
            "audio_roles": ["reference", "comparison"]
        }))
        result = self.run_cli("--wav-scp", self.scp, comparison)
        self.assertEqual(result.returncode, 0, result.stderr)
        row = self.rows()[0]
        self.assertEqual(row["target"], 0.625)
        self.assertEqual(row["request"]["audio_roles"], ["reference", "comparison"])
        self.assertEqual([(self.output.parent / name).resolve() for name in row["request"]["audio"]],
                         [self.audio, second])

    def test_score_and_invalid_cases_leave_no_partial_output(self):
        self.write("request.json", json.dumps({
            "task": "score", "question": "Rate the sound.", "criteria": ["poor", "fair", "good"],
            "score_values": [1, 3, 5]
        }))
        for targets in ("a 1.25\n", "a 1.25\nb 0\nz 2\n", "a 1.25\nb 0\nb 2\n",
                        "a 1.25\nb NaN\n", "a 1.25\nb 4\n"):
            with self.subTest(targets=targets):
                self.write("labels.txt", targets)
                self.assertNotEqual(self.run_cli("--wav-scp", self.scp).returncode, 0)
                self.assertFalse(self.output.exists())
        self.write("labels.txt", "b 2\na 1.25\n")
        result = self.run_cli("--wav-scp", self.scp)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.rows()[1]["target"], 1.25)
        self.assertEqual(self.rows()[1]["request"]["score_values"], [1, 3, 5])

    def test_output_parent_symlink_resolves_relative_audio(self):
        outside = self.root / "actual" / "nested"
        outside.mkdir(parents=True)
        alias = self.root / "alias"
        try:
            alias.symlink_to(outside, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"Directory symlink unavailable: {error}")
        self.output = alias / "samples.jsonl"
        result = self.run_cli("--wav-scp", self.scp)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.output.parent / self.rows()[0]["request"]["audio"][0]).resolve(), self.audio)

    def test_streaming_targets_match_the_number_of_audio_steps(self):
        self.write("request.json", json.dumps({
            "task": "noul", "question": "Is there speech?", "streaming": True
        }))
        self.write("labels.txt", "a [0.25]\nb [0, 1]\n")
        failed = self.run_cli("--wav-scp", self.scp)
        self.assertNotEqual(failed.returncode, 0)
        self.assertFalse(self.output.exists())
        self.write("labels.txt", "a [0.25]\nb [1]\n")
        result = self.run_cli("--wav-scp", self.scp)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([row["target"] for row in self.rows()], [[1], [0.25]])

    def test_tutorial_labels_cover_each_published_nano_split(self):
        nano = SCRIPT.parents[2] / "industrial_data_pretraining" / "fun_asr_nano" / "data"
        example = SCRIPT.parent / "nano_language"
        candidates = json.loads((example / "request.json").read_text())["criteria"]
        for split, targets, count in [("train", "train", 20), ("val", "validation", 10)]:
            with self.subTest(split=split):
                recordings = [row.split(maxsplit=1)[0] for row in
                              (nano / f"{split}_wav.scp").read_text().splitlines() if row.strip()]
                labels = [row.split(maxsplit=1) for row in
                          (example / f"{targets}.targets").read_text().splitlines() if row.strip()]
                self.assertEqual(len(recordings), count)
                self.assertCountEqual(recordings, [key for key, _ in labels])
                self.assertEqual(set(candidates), {label for _, label in labels})

    def test_remote_index_materializes_reusable_audio(self):
        payload = self.audio.read_bytes()
        accesses = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                accesses.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload[:32] if len(accesses) == 1 else payload)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/clip.wav"
                self.write("wav.scp", f"b {url}\na {url}\n")
                failed = self.run_cli("--wav-scp", self.scp)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn("--download-dir", failed.stderr)
                self.assertFalse(self.output.exists())
                cache = self.root / "downloaded"
                incomplete = self.run_cli("--wav-scp", self.scp, "--download-dir", cache)
                self.assertNotEqual(incomplete.returncode, 0)
                self.assertFalse(self.output.exists())
                self.assertEqual(list(cache.iterdir()), [])
                good = self.run_cli("--wav-scp", self.scp, "--download-dir", cache)
                self.assertEqual(good.returncode, 0, good.stderr)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(accesses, ["/clip.wav", "/clip.wav"])
        self.output = self.root / "offline.jsonl"
        offline = self.run_cli("--wav-scp", self.scp, "--download-dir", cache)
        self.assertEqual(offline.returncode, 0, offline.stderr)
        cached = (self.output.parent / self.rows()[0]["request"]["audio"][0]).resolve()
        self.assertEqual(cached.parent, cache)
        self.assertEqual(cached.read_bytes(), payload)
