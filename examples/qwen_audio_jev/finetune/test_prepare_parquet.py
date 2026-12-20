"""Exercise the local embedded-audio importer through its CLI."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ModuleNotFoundError:
    pa = pq = None


@unittest.skipUnless(pa is not None, "Install pyarrow for the Parquet importer tests")
@unittest.skipUnless(os.environ.get("JEV_SOURCE"), "Set JEV_SOURCE to a Jev SDK checkout")
class ParquetInputTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.output = self.root / "data" / "train.jsonl"
        self.request = self.root / "request.json"
        self.template = {"task": "choice", "question_id": "intent", "question": "Which intent?",
                         "criteria": {"pay": "Pay a bill.", "balance": "Check the balance."}}
        self.request.write_text(json.dumps(self.template))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(bytes(3200))
        self.wav = buf.getvalue()

    def shard(self, name, ids, targets, names=None, audio=None, speakers=None, speaker_names=None):
        values = audio or [{"path": "../../escape.wav", "bytes": self.wav} for _ in ids]
        table = pa.table({"uid": ids, "recording": pa.array(values, type=pa.struct([
            ("bytes", pa.binary()), ("path", pa.string())])), "label": targets})
        if speakers is not None:
            table = table.append_column("caller", pa.array(speakers))
        features = {key: {"_type": "ClassLabel", "names": labels}
                    for key, labels in [("label", names), ("caller", speaker_names)] if labels is not None}
        if features:
            info = {"info": {"features": features}}
            table = table.replace_schema_metadata({b"huggingface": json.dumps(info).encode()})
        dest = self.root / name
        pq.write_table(table, dest)
        return dest

    def run_cli(self, *shards, speaker_column=None):
        options = ["--speaker-column", speaker_column] if speaker_column is not None else []
        return subprocess.run([sys.executable, str(Path(__file__).with_name("prepare_parquet.py")),
                               "--jev-source", os.environ["JEV_SOURCE"], "--parquet", *map(str, shards),
                               "--audio-column", "recording", "--id-column", "uid", "--target-column", "label",
                               "--request", str(self.request), "--split", "train", "--output", str(self.output),
                               *options],
                              capture_output=True, text=True)

    def test_speaker_ids_preserve_text_and_numbers_and_decode_each_shard(self):
        a = self.shard("a.parquet", ["1", "2"], [1, 0], ["pay", "balance"],
                       speakers=[0, 1], speaker_names=["甲", "乙"])
        b = self.shard("b.parquet", ["3"], ["pay"], speakers=[1], speaker_names=["乙", "甲"])
        c = self.shard("c.parquet", ["4"], ["pay"], speakers=[0])
        d = self.shard("d.parquet", ["5"], ["pay"], speakers=["001"])
        result = self.run_cli(a, b, c, d, speaker_column="caller")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["provenance"]["speaker_id"] for r in rows], ["甲", "乙", "甲", 0, "001"])
        self.assertEqual([r["target"] for r in rows], ["balance", "pay", "pay", "pay", "pay"])

    def test_speaker_column_is_opt_in(self):
        shard = self.shard("rows.parquet", [1], ["pay"], speakers=["private"])
        result = self.run_cli(shard)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("provenance", json.loads(self.output.read_text()))
        self.assertNotIn("private", self.output.read_text())

    def test_missing_or_invalid_speaker_does_not_publish_a_partial_split(self):
        first = self.shard("good.parquet", [1], ["pay"], speakers=[42])
        for values, names in [(None, None), ([None], None), ([" "], None), ([True], None), ([1.5], None),
                              ([2], ["a", "b"]), ([-1], ["a", "b"]), ([0], [" "])]:
            with self.subTest(values=values):
                bad = self.shard("bad.parquet", [2], ["pay"], speakers=values, speaker_names=names)
                result = self.run_cli(first, bad, speaker_column="caller")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("bad.parquet", result.stderr)
                self.assertIn("caller", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(self.output.exists())

    def test_shard_class_names_exact_bytes_and_template_order(self):
        a = self.shard("part1.parquet", ["folder/a b"], [1], ["balance", "pay"])
        b = self.shard("part2.parquet", ["../another"], [1], ["pay", "balance"],
                       audio=[{"path": None, "bytes": self.wav}])
        result = self.run_cli(a, b)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in self.output.read_text().splitlines()]
        self.assertEqual([(row["id"], row["target"]) for row in rows],
                         [("folder/a b", "pay"), ("../another", "balance")])
        files = []
        for row in rows:
            request = row["request"].copy()
            audio, = request.pop("audio")
            self.assertFalse(Path(audio).is_absolute())
            path = (self.output.parent / audio).resolve()
            self.assertTrue(path.is_relative_to(self.output.parent))
            self.assertEqual(path.read_bytes(), self.wav)
            self.assertEqual(request, self.template)
            self.assertEqual(list(request["criteria"]), ["pay", "balance"])
            files.append(path)
        self.assertEqual(files[0], files[1])
        self.assertFalse((self.root / "escape.wav").exists())
        original = self.output.read_bytes()
        self.assertNotEqual(self.run_cli(b).returncode, 0)
        self.assertEqual(self.output.read_bytes(), original)

    def test_invalid_rows_identify_source_without_publishing_a_manifest(self):
        cases = [
            (["one"], [-1], ["balance", "pay"], None, "ClassLabel"),
            (["one"], [2], ["balance", "pay"], None, "ClassLabel"),
            (["one"], [1], None, None, "Choice"),
            (["one"], ["missing"], None, None, "target"),
            (["one"], ["pay"], None, [{"path": "/tmp/private.wav", "bytes": None}], "embedded"),
            (["one", "one"], ["pay", "pay"], None, None, "id"),
        ]
        for i, (ids, targets, labels, audios, message) in enumerate(cases):
            with self.subTest(i=i):
                shard = self.shard(f"case-{i}.parquet", ids, targets, labels, audios)
                result = self.run_cli(shard)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message.lower(), result.stderr.lower())
                self.assertIn(shard.name, result.stderr)
                self.assertFalse(self.output.exists())

    def test_plain_text_choice_numeric_id_and_probability(self):
        shard = self.shard("words.parquet", [42], ["balance"])
        result = self.run_cli(shard)
        self.assertEqual(result.returncode, 0, result.stderr)
        doc = json.loads(self.output.read_text())
        self.assertEqual((doc["id"], doc["target"]), ("42", "balance"))
        self.output = self.output.with_name("likelihood.jsonl")
        self.request.write_text(json.dumps({"task": "noul", "question": "Is speech present?"}))
        shard = self.shard("votes.parquet", ["q"], [0.375])
        result = self.run_cli(shard)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(self.output.read_text())["target"], 0.375)

    def test_score_uses_level_index_and_refuses_categorical_target(self):
        self.request.write_text(json.dumps({"task": "score", "question": "Rate the call.",
                                            "criteria": ["bad", "fair", "good"], "score_values": [1, 3, 5]}))
        result = self.run_cli(self.shard("class.parquet", ["q"], [1], ["bad", "fair", "good"]))
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        result = self.run_cli(self.shard("scores.parquet", ["q"], [1.25]))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(self.output.read_text())["target"], 1.25)

    def test_empty_shard_and_cache_symlink(self):
        empty = self.shard("empty.parquet", [], [])
        result = self.run_cli(empty)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        media = self.output.with_name(self.output.name + ".audio")
        media.rmdir()
        outside = self.root / "elsewhere"
        outside.mkdir()
        media.symlink_to(outside, target_is_directory=True)
        result = self.run_cli(self.shard("part.parquet", ["one"], ["pay"]))
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(outside.iterdir()), [])

    def test_existing_wrong_cached_audio_is_never_replaced(self):
        file = self.shard("part.parquet", ["one"], ["pay"])
        self.assertEqual(self.run_cli(file).returncode, 0)
        audio = self.output.parent / json.loads(self.output.read_text())["request"]["audio"][0]
        self.output.unlink()
        audio.write_bytes(b"keep existing data")
        result = self.run_cli(file)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(audio.read_bytes(), b"keep existing data")
        self.assertFalse(self.output.exists())
