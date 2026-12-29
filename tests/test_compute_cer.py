import json
import runpy
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "runtime/llama.cpp/benchmarks/compute_cer.py"


class ComputeCerTest(unittest.TestCase):
    def test_benchmark_commands_save_transcripts_without_decoding_token_ids(self):
        guide = SCRIPT.with_name("README.md").read_text(encoding="utf-8")
        example = guide.split("## Producing hypotheses", 1)[1].split("```bash", 1)[1].split("```", 1)[0]
        commands = [
            shlex.split(line.replace("$k", "voice note"), comments=True)
            for line in example.splitlines()
        ]
        commands = [args for args in commands if args]
        expected = {"sensevoice", "paraformer", "cli"}
        self.assertEqual(len(commands), len(expected))
        self.assertEqual({args[0] for args in commands}, {f"build/bin/llama-funasr-{name}" for name in expected})
        for args in commands:
            with self.subTest(tool=args[0]):
                self.assertNotIn("--ids", args)
                self.assertEqual(args[args.index("-a") + 1], "voice note.wav")
                self.assertEqual(args[-2:], [">", "voice note.txt"])

    def test_distance_with_shared_ends(self):
        distance = runpy.run_path(str(SCRIPT))["edist"]
        for ref, hyp, expected in [
            ("", "abc", 3),
            ("哈哈哈", "哈哈", 1),
            ("abcabc", "abc", 3),
            ("一二三四", "一三四", 1),
            ("abc", "xyz", 3),
            ("前" * 1000 + "你好" + "后" * 1000, "前" * 1000 + "您好" + "后" * 1000, 1),
        ]:
            self.assertEqual(distance(ref, hyp), expected)
            self.assertEqual(distance(hyp, ref), expected)

    def test_reference_identifiers_match_hypothesis_files(self):
        cases = [
            ({"id": "0072"}, "0072"),
            ({"key": "utt"}, "utt"),
            ({"id": 7}, "007"),
            ({"key": 7}, "007"),
            ({"id": "source", "key": "utt"}, "utt"),
        ]
        for fields, stem in cases:
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                refs = root / "refs.json"
                refs.write_text(json.dumps([{**fields, "ref": "가나"}]), encoding="utf-8")
                (root / f"{stem}.txt").write_text("나", encoding="utf-8")
                output = subprocess.check_output(
                    [sys.executable, SCRIPT, "--refs", refs, "--hyp_dir", root],
                    text=True,
                )
                self.assertEqual(output.strip(), "files=1  micro-CER=50.00%")


class ScoringCoverageTest(unittest.TestCase):
    def score(self, refs, transcripts, *, timing=None, isolated=False, folder="hyps"):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref_path = root / "refs.json"
            ref_path.write_text(json.dumps(refs), encoding="utf-8")
            hyps = root / folder
            hyps.mkdir()
            for name, text in transcripts.items():
                (hyps / f"{name}.txt").write_text(text, encoding="utf-8")
            cmd = [sys.executable]
            if isolated:
                cmd.append("-S")
            cmd.extend([SCRIPT, "--refs", ref_path, "--hyp_dir", hyps])
            if timing is not None:
                times = root / "times.txt"
                times.write_text(timing, encoding="utf-8")
                cmd.extend(["--time_file", times])
            return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")

    def test_no_match_has_no_score(self):
        result = self.score([{"id": "0072", "ref": "你好"}], {"072": "你好"})
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("micro-CER", result.stdout)
        self.assertIn("No matching", result.stderr)
        self.assertIn("0072.txt", result.stderr)

    def test_empty_normalized_reference_has_no_score(self):
        result = self.score([{"key": "a", "ref": "<|zh|>。"}], {"a": ""})
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("micro-CER", result.stdout)
        self.assertIn("no reference characters", result.stderr)

    def test_partial_result_warns_about_missing_files(self):
        refs = [{"id": "a", "ref": "abcd"}, {"id": "b", "ref": "abc"}]
        result = self.score(refs, {"a": "abc", "unrelated": "xyz"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "files=1  micro-CER=25.00%")
        self.assertIn("1 of 2", result.stderr)
        self.assertIn("b.txt", result.stderr)

    def test_colliding_stems_do_not_overwrite_references(self):
        refs = [{"id": 7, "ref": "a"}, {"key": "007", "ref": "b"}]
        result = self.score(refs, {"007": "b"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Duplicate", result.stderr)
        self.assertNotIn("micro-CER", result.stdout)

    def test_no_identifier(self):
        result = self.score([{"ref": "a"}], {"None": "a"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("id", result.stderr)
        self.assertIn("key", result.stderr)

    def test_micro_average_and_timing_without_site_packages(self):
        refs = [
            {"id": "说话人.甲", "ref": "你好！", "duration": 3},
            {"key": 7, "ref": "ABCD", "duration": 1},
        ]
        result = self.score(
            refs,
            {"说话人.甲": "<|zh|>好", "007": "abcd", "extra": "ignored"},
            timing="说话人.甲 0.75\n007 0.25\n",
            isolated=True,
            folder="clips [1]",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout.strip(), "files=2  micro-CER=16.67%  RTF=0.2500 (4.0x real-time)")

    def test_timing_preserves_spaces_in_transcript_stems(self):
        refs = [
            {"id": "clip", "ref": "가", "duration": 2},
            {"id": "clip 2", "ref": "나", "duration": 2},
        ]
        result = self.score(
            refs,
            {"clip": "가", "clip 2": "나"},
            timing="clip 0.25\nclip 2 0.75\n",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(), "files=2  micro-CER=0.00%  RTF=0.2500 (4.0x real-time)"
        )

    def test_exact_and_empty_files_both_count(self):
        refs = [{"key": "u", "ref": "你好"}]
        for text, expected in (("你好", "0.00%"), ("", "100.00%")):
            with self.subTest(text=text):
                result = self.score(refs, {"u": text})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), f"files=1  micro-CER={expected}")

    def test_missing_duration_excludes_only_the_timing(self):
        refs = [{"id": "a", "ref": "가", "duration": 2}, {"id": "b", "ref": "나"}]
        result = self.score(refs, {"a": "가", "b": "다"}, timing="a 0.5\nb 1.0\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.strip(), "files=2  micro-CER=50.00%  RTF=0.2500 (4.0x real-time)"
        )
        self.assertIn("duration", result.stderr)
        self.assertIn("RTF", result.stderr)

    def test_invalid_optional_timing_does_not_change_other_scores(self):
        for duration, runtime in (
            (None, "1"), ("unknown", "1"), ("NaN", "1"), ("inf", "1"),
            (4, "nan"), (4, "inf"), (4, "-0.1"),
        ):
            with self.subTest(duration=duration, runtime=runtime):
                refs = [
                    {"id": "a", "ref": "甲", "duration": "2"},
                    {"id": "b", "ref": "乙", "duration": duration},
                ]
                result = self.score(refs, {"a": "甲", "b": ""}, timing=f"a 0.5\nb {runtime}\n", isolated=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "files=2  micro-CER=50.00%  RTF=0.2500 (4.0x real-time)")
                self.assertIn("RTF excludes 1", result.stderr)

    def test_empty_list_has_no_score(self):
        result = self.score([], {})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("reference list is empty", result.stderr)
        self.assertNotIn("micro-CER", result.stdout)
