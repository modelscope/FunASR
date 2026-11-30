import unittest
import os
from pathlib import Path
from unittest.mock import patch

from funasr import AutoModel
from funasr.register import tables


class JevAdapterTests(unittest.TestCase):
    def test_registry_is_available_without_optional_worker(self):
        self.assertIn("Qwen-Audio-Jev", tables.model_classes)

    def test_local_model_does_not_resolve_a_hub_alias(self):
        with patch("funasr.auto.auto_model.download_model", side_effect=AssertionError("network lookup")):
            with self.assertRaisesRegex(ValueError, "jev_checkpoint"):
                AutoModel(model="Qwen-Audio-Jev", device="cpu", disable_update=True)

    def test_asr_postprocessors_are_rejected_before_construction(self):
        with self.assertRaisesRegex(ValueError, "decision"):
            AutoModel(model="Qwen-Audio-Jev", vad_model="fsmn-vad", disable_update=True)

    @unittest.skipUnless(os.environ.get("JEV_TEST_CHECKPOINT") and os.environ.get("JEV_TEST_AUDIO"),
                         "requires an explicitly supplied local checkpoint and audio file on one CUDA GPU")
    def test_generate_real_local_choice(self):
        model = AutoModel(model="Qwen-Audio-Jev", jev_checkpoint=os.environ["JEV_TEST_CHECKPOINT"],
                          device="cuda:0", disable_update=True, disable_pbar=True)
        with self.assertRaisesRegex(ValueError, "dictionary"):
            model.generate(input="not-a-request")
        req = {"question_id": "clip", "audio": str(Path(os.environ["JEV_TEST_AUDIO"]).resolve(strict=True)),
               "question": "Which sound is present?", "task": "choice", "criteria": ["speech", "music"]}
        result = model.generate(input=req, key="test-clip")
        self.assertEqual([row["key"] for row in result], ["test-clip"])
        answer = result[0]["decision"]["answers"]["clip"]
        self.assertIn(answer["choice"], req["criteria"])
        self.assertEqual(set(answer["probabilities"]), set(req["criteria"]))
        self.assertAlmostEqual(sum(answer["probabilities"].values()), 1.0, places=5)
