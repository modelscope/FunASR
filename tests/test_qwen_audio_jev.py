import unittest
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from funasr import AutoModel
from funasr.register import tables


class JevRequestKeyTests(unittest.TestCase):
    def setUp(self):
        self.auto = AutoModel.__new__(AutoModel)
        self.auto.kwargs = {"model": "Qwen-Audio-Jev", "disable_pbar": True}
        self.auto.vad_model = self.auto.punc_model = None
        self.auto.model = torch.nn.Linear(1, 1)
        self.calls = []

        def record(data_in, key, **kwargs):
            self.calls.append(len(data_in))
            return [{"key": k, "request": r["question_id"]} for k, r in zip(key, data_in)], {}

        self.auto.model.inference = record
        self.requests = [{"question_id": x} for x in ("first", "second", "third")]

    def test_invalid_batch_size_fails_before_processing_requests(self):
        for size in (-1, 0, True, False, 1.5, "2"):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, "batch_size must be a positive integer"):
                    self.auto.generate(input=self.requests, batch_size=size)
                self.assertEqual(self.calls, [])

    def test_positive_numpy_batch_sizes_preserve_request_order(self):
        for size in (np.int64(2), np.uint64(2)):
            with self.subTest(size=size):
                self.calls.clear()
                rows = self.auto.generate(input=self.requests, batch_size=size)
                self.assertEqual(self.calls, [2, 1])
                self.assertEqual([row["request"] for row in rows], ["first", "second", "third"])

    def test_batch_keys_follow_requests_across_internal_batches(self):
        keys = ("third-file", "first-file", "second-file")
        result = self.auto.generate(input=self.requests, key=keys, batch_size=2)
        self.assertEqual(self.calls, [2, 1])
        self.assertEqual([(r["key"], r["request"]) for r in result],
                         list(zip(keys, ("first", "second", "third"))))

    def test_malformed_keys_are_rejected_before_the_first_worker(self):
        for keys in ("", 42, [], ["one"], ["a", "b", "c", "d"], ["a", 1, "c"], ["a", "", "c"]):
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, "key"):
                self.auto.generate(input=self.requests, key=keys)
        self.assertEqual(self.calls, [])

    def test_single_and_generated_keys_keep_their_existing_contract(self):
        self.assertEqual(self.auto.generate(input=self.requests[0], key="one")[0]["key"], "one")
        shared = self.auto.generate(input=self.requests, key="group")
        self.assertEqual([r["key"] for r in shared], ["group"] * len(self.requests))
        self.assertEqual(self.auto.generate(input=self.requests[:1], key=["one"])[0]["key"], "one")
        keys = [r["key"] for r in self.auto.generate(input=self.requests)]
        self.assertTrue(all(isinstance(k, str) and k for k in keys))
        self.assertEqual(len(set(keys)), len(self.requests))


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
