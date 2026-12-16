"""Run with the pinned Jev source's src/ on PYTHONPATH."""
import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import wave

from dataset import JevDataset, validate_manifests


requires_jev_data = unittest.skipUnless(
    find_spec("qwen_audio_jev") is not None and find_spec("qwen_audio_jev.data") is not None,
    "requires the Qwen-Audio-Jev labelled data reader",
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        with wave.open(str(self.root / "clip.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(2560 * 2))

    def write(self, filename, split, key, target="second"):
        row = {
            "id": key, "split": split, "task_id": "classification",
            "request": {"task": "choice", "question": "Which sound?",
                        "criteria": {"second": None, "first": None}, "audio": ["clip.wav"]},
            "target": target,
        }
        path = self.root / filename
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return path

    @requires_jev_data
    def test_normalization_and_order(self):
        train = self.write("train.jsonl", "train", "one")
        val = self.write("val.jsonl", "validation", "two")
        self.assertEqual(validate_manifests(train, val), ["choice"])
        data = JevDataset(train, is_training=True)
        self.assertEqual(data.collator([data[0]])["rows"], [data[0]])
        self.assertEqual(list(data[0]["request"]["criteria"]), ["second", "first"])
        self.assertEqual(data[0]["request"]["audio"], [str((self.root / "clip.wav").resolve())])

    @requires_jev_data
    def test_invalid_splits_labels_and_shared_ids(self):
        for split in ("demo", "validation", "test"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                JevDataset(self.write("train.jsonl", split, "one"), is_training=True)
        with self.assertRaisesRegex(ValueError, "validation"):
            JevDataset(self.write("val.jsonl", "train", "one"), is_training=False)
        with self.assertRaisesRegex(ValueError, "criteria"):
            JevDataset(self.write("train.jsonl", "train", "one", "other"), is_training=True)
        with self.assertRaisesRegex(ValueError, "ID"):
            validate_manifests(self.write("train.jsonl", "train", "one"),
                               self.write("val.jsonl", "validation", "one"))

    @requires_jev_data
    def test_head_only_validation_needs_a_trainable_decision(self):
        train = self.write("train.jsonl", "train", "one")
        val = self.write("val.jsonl", "validation", "two")
        row = json.loads(val.read_text())
        row["request"].update(task="score", criteria=["low", "high"])
        row["target"] = 1
        val.write_text(json.dumps(row) + "\n")

        with self.assertRaisesRegex(ValueError, "choice.*score"):
            validate_manifests(train, val)
        for mode in ("adaptor", "all"):
            with self.subTest(trainable=mode):
                self.assertEqual(validate_manifests(train, val, trainable=mode), ["choice"])

        # A mixed validation set can still measure changes to the Choice head.
        other = self.write("more.jsonl", "validation", "three")
        val.write_text(val.read_text() + other.read_text())
        self.assertEqual(validate_manifests(train, val), ["choice"])

    @requires_jev_data
    def test_base_rejects_streaming_on_either_split(self):
        for split in ("train", "validation"):
            train = self.write("train.jsonl", "train", "one")
            val = self.write("val.jsonl", "validation", "two")
            path = train if split == "train" else val
            row = json.loads(path.read_text())
            row["request"]["streaming"] = True
            row["target"] = ["second"]
            path.write_text(json.dumps(row) + "\n")
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "Tiny"):
                validate_manifests(train, val, variant="qwen-audio-3.1-jev")
            self.assertEqual(validate_manifests(train, val, variant="qwen-audio-3.1-jev-tiny"),
                             ["choice"])

    @requires_jev_data
    def test_soft_labels_and_masked_tail(self):
        from dataset import load_rows

        manifest = self.root / "stream.jsonl"
        row = {"id": "snr", "split": "train", "request": {
            "task": "score", "question": "Rate audio_0", "criteria": ["low", "mid", "high"],
            "audio": ["clip.wav"], "streaming": True, "pad_final_chunk": True},
            "target": [-100, 1.25], "supervision_mask": [0, 1]}
        with wave.open(str(self.root / "clip.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes((2560 + 10) * 2))
        manifest.write_text(json.dumps(row))
        self.assertEqual(load_rows(manifest, "train")[0]["target"], [-100, 1.25])
        for changes in ({"target": [-100, 3]}, {"supervision_mask": [0, 0]},
                        {"supervision_mask": [1]}, {"target": [1], "supervision_mask": [1]}):
            manifest.write_text(json.dumps({**row, **changes}))
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "stream.jsonl:1"):
                load_rows(manifest, "train")
        manifest.write_text(json.dumps(row) + "\n" + json.dumps(row))
        with self.assertRaisesRegex(ValueError, "stream.jsonl:2"):
            load_rows(manifest, "train")

    def test_weight_selection_is_bound_to_run(self):
        from export import select_weights

        run = self.root / "run"
        run.mkdir()
        best = run / "model.pt.best"
        best.touch()
        foreign = self.root / "model.pt.best"
        foreign.touch()
        (run / "model.pt").symlink_to(foreign)
        self.assertEqual(select_weights(run, Path("model.pt.best")), best.resolve())
        self.assertEqual(select_weights(run, best), best.resolve())
        for candidate in (foreign, None, Path("../model.pt.best")):
            with self.subTest(candidate=candidate), self.assertRaisesRegex(ValueError, "run"):
                select_weights(run, candidate)

    def test_changed_base_is_rejected_and_legacy_is_identified(self):
        from train import verify_base_identity

        verify_base_identity({"base_stat_sha256": "same"}, "same")
        with self.assertRaisesRegex(ValueError, "base checkpoint"):
            verify_base_identity({"base_stat_sha256": "old"}, "new")
        with self.assertWarnsRegex(UserWarning, "legacy"):
            verify_base_identity({}, "new")

    def test_export_rejects_incompatible_tensor(self):
        from export import checked_state

        value = SimpleNamespace(shape=(3, 5), dtype="bf16")
        current = {"jev_decision_head.choice.weight": value, "language_model.layer": value}
        key = "jev.jev_decision_head.choice.weight"
        self.assertEqual(checked_state(current, {key: value}, "heads"),
                         {"jev_decision_head.choice.weight": value})
        for shape, dtype in [((2, 5), "bf16"), ((3, 5), "fp32")]:
            with self.subTest(shape=shape, dtype=dtype), self.assertRaisesRegex(ValueError, "tensor"):
                checked_state(current, {key: SimpleNamespace(shape=shape, dtype=dtype)}, "heads")


if __name__ == "__main__":
    unittest.main()
