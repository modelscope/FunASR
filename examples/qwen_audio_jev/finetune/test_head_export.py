import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

from export import copy_checkpoint_assets, export
from train import device_model_conf, record_base_receipt


class FullExportAssetsTests(unittest.TestCase):
    def test_full_export_copies_the_runtimes_registered_by_the_base(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "base"
            output = Path(directory) / "full"
            base.mkdir()
            output.mkdir()
            modules = ("feature_extraction_jev.py", "pipeline_jev.py", "modeling_jev_decision.py")
            for name in modules:
                (base / name).write_bytes(name.encode("ascii"))
            (base / "HF_EXPORT_COMPLETE.json").write_bytes(b"original base receipt")
            copy_checkpoint_assets(base, output)
            self.assertEqual({path.name for path in output.iterdir()}, set(modules))
            for name in modules:
                self.assertEqual((output / name).read_bytes(), (base / name).read_bytes())


class CompactExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base"
        self.base.mkdir()
        self.sdk = Path(os.environ["JEV_SOURCE"]).resolve()
        from train import use_jev_source
        use_jev_source(self.sdk)
        from qwen_audio_jev.hf_runner import digest_file, inspect_hf_checkpoint
        self.digest = digest_file
        self.original = {}
        for task, width in (("choice", 2), ("noul", 1), ("score", 3)):
            for suffix, shape in (("weight", (width, 4)), ("bias", (width,))):
                self.original[f"jev_decision_head.{task}.{suffix}"] = torch.zeros(shape).bfloat16()
        save_file({**self.original, "audio_encoder.sample": torch.ones(1)}, self.base / "model.safetensors")
        config = dict(model_type="qwen_audio_jev", variant="tiny", text_config={"hidden_size": 4},
                      max_choice_options=2, max_score_levels=3)
        (self.base / "config.json").write_text(json.dumps(config))
        for name in ("tokenizer.json", "tokenizer_config.json", "mel_filters.npz"):
            (self.base / name).write_bytes(b"{}")
        files = [{"file": p.name, "sha256": self.digest(p), "bytes": p.stat().st_size} for p in self.base.iterdir()]
        self.receipt = self.base / "HF_EXPORT_COMPLETE.json"
        self.receipt.write_text(json.dumps(dict(format="huggingface_qwen_audio_jev_v1", status="PASS", files=files)))
        self.pin = self.digest(self.receipt)
        self.run = self.root / "run"
        self.run.mkdir()
        self.conf = dict(model="JevFinetune", base_stat_sha256=inspect_hf_checkpoint(self.base)["stat_sha256"],
                         base_receipt_sha256=self.pin, model_conf=dict(jev_source=str(self.sdk),
                         jev_checkpoint=str(self.base), active_heads=["choice"], trainable="heads"))
        self.state = {"jev." + k: v.clone() for k, v in self.original.items()}
        self.out = self.root / "out"

    def invoke(self, **kwargs):
        OmegaConf.save(self.conf, self.run / "config.yaml")
        torch.save({"state_dict": self.state}, self.run / "model.pt.best")
        export(self.run, self.out, Path("model.pt.best"), decision_head=True, **kwargs)

    def test_cpu_training_scope_and_legacy_resume_identity(self):
        from qwen_audio_jev.variants import JEV, JEV_TINY

        self.assertEqual(device_model_conf("cpu", JEV_TINY, "heads"), {"training_device": "cpu"})
        for variant in (JEV_TINY, JEV):
            for mode in ("heads", "adaptor", "all"):
                self.assertEqual(device_model_conf("cuda", variant, mode), {})
                if (variant, mode) != (JEV_TINY, "heads"):
                    with self.subTest(variant=variant, mode=mode), self.assertRaisesRegex(ValueError, "Tiny"):
                        device_model_conf("cpu", variant, mode)

    def test_fp32_cpu_head_exports_at_the_original_precision(self):
        from qwen_audio_jev.decision_head import read_descriptor, verified_tensors
        self.conf["model_conf"]["training_device"] = "cpu"
        self.state = {k: v.float() for k, v in self.state.items()}
        name = "jev.jev_decision_head.choice.bias"
        self.state[name].fill_(0.1701)
        self.invoke()
        restored = verified_tensors(self.base, read_descriptor(self.out / "decision-head.json"))
        self.assertEqual(restored["bias"].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(restored["bias"], self.state[name].bfloat16()))

    def test_fp32_export_rejects_unrecorded_precision_or_changed_inactive_head(self):
        self.state = {k: v.float() for k, v in self.state.items()}
        with self.assertRaisesRegex(ValueError, "dtype"):
            self.invoke()
        self.conf["model_conf"]["training_device"] = "cpu"
        self.state["jev.jev_decision_head.noul.bias"].fill_(1e-42)
        with self.assertRaisesRegex(ValueError, "inactive"):
            self.invoke()
        self.assertFalse(self.out.exists())

    def test_all_three_heads_match_the_native_checkpoint(self):
        from qwen_audio_jev.decision_head import read_descriptor, verified_tensors
        for task in ("choice", "noul", "score"):
            with self.subTest(task=task):
                self.out = self.root / task
                self.conf["model_conf"]["active_heads"] = [task]
                name = f"jev.jev_decision_head.{task}.bias"
                self.state[name].fill_(2)
                self.invoke()
                result = verified_tensors(self.base, read_descriptor(self.out / "decision-head.json"))
                self.assertTrue(torch.equal(result["bias"], self.state[name]))
                self.assertEqual({p.name for p in self.out.iterdir()}, {"decision-head.json", task + ".safetensors"})
                self.state[name].zero_()

    def test_require_one_head_and_preserve_frozen_parameters(self):
        for mode, heads in (("adaptor", ["choice"]), ("all", ["choice"]), ("heads", ["noul", "choice"])):
            self.conf["model_conf"].update(trainable=mode, active_heads=heads)
            with self.assertRaisesRegex(ValueError, "single"):
                self.invoke()
        self.conf["model_conf"].update(trainable="heads", active_heads=["choice"])
        self.state["jev.jev_decision_head.score.bias"].fill_(1)
        with self.assertRaisesRegex(ValueError, "inactive"):
            self.invoke()
        self.assertFalse(self.out.exists())

    def test_legacy_pin_requires_original_stat_and_current_base_bytes(self):
        del self.conf["base_receipt_sha256"]
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.invoke()
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.invoke(base_receipt_sha256="0" * 64)
        self.conf["base_stat_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "base checkpoint"):
            self.invoke(base_receipt_sha256=self.pin)
        del self.conf["base_stat_sha256"]
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.invoke(base_receipt_sha256=self.pin)
        self.assertFalse(self.out.exists())

    def test_bad_saved_pin_and_changed_frontend(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.invoke(base_receipt_sha256="0" * 64)
        (self.base / "tokenizer.json").write_bytes(b"xx")
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            self.invoke()
        self.assertFalse(self.out.exists())

    def test_abort_then_retry_and_existing_outputs(self):
        self.conf["model_conf"]["objective"] = "rlcd"
        self.state["rlcd_step"] = torch.tensor(3)
        with patch("qwen_audio_jev.decision_head.verified_tensors", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.invoke()
        self.assertFalse(self.out.exists())
        self.invoke()
        old = (self.out / "decision-head.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "new export"):
            self.invoke()
        self.assertEqual(old, (self.out / "decision-head.json").read_bytes())

    def test_store_original_receipt_and_preserve_legacy_resume(self):
        config = {}
        record_base_receipt(config, self.base)
        self.assertEqual(config["base_receipt_sha256"], self.pin)
        legacy = {}
        record_base_receipt(legacy, self.base, previous={})
        self.assertNotIn("base_receipt_sha256", legacy)
        with self.assertRaisesRegex(ValueError, "receipt"):
            record_base_receipt({}, self.base, previous={"base_receipt_sha256": "0" * 64})
        (self.base / "tokenizer.json").write_bytes(b"xx")
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            record_base_receipt({}, self.base)


if __name__ == "__main__":
    unittest.main()
