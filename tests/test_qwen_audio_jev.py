import unittest
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, patch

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
    def make_cpu_adapter(self, runner):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        module = ModuleType("qwen_audio_jev.hf_runner")
        module.JevModel = Mock(return_value=runner)
        with patch.dict("sys.modules", {"qwen_audio_jev.hf_runner": module}):
            return AutoModel(model="Qwen-Audio-Jev", jev_checkpoint=work.name, device="cpu",
                             disable_update=True, disable_pbar=True)

    def test_install_hint_only_for_a_missing_sdk(self):
        adapter = tables.model_classes["Qwen-Audio-Jev"]
        original_import = __import__

        def import_module(name, *args, **kwargs):
            if name == "qwen_audio_jev.hf_runner":
                raise ModuleNotFoundError(name=missing)
            return original_import(name, *args, **kwargs)

        with TemporaryDirectory() as root, patch("builtins.__import__", import_module):
            missing = "qwen_audio_jev"
            with self.assertRaisesRegex(ImportError, r"wheel.*\[hf\].*Qwen-Audio-Jev/releases"):
                adapter(jev_checkpoint=root, device="cpu")
            missing = "transformers"
            with self.assertRaises(ModuleNotFoundError) as failure:
                adapter(jev_checkpoint=root, device="cpu")
            self.assertEqual(failure.exception.name, missing)

    def test_share_worker_within_each_batch_and_keep_keys_on_single_tail(self):
        requests = [{"question_id": str(i)} for i in range(5)]
        keys = ["clip-4", "clip-3", "clip-2", "clip-1", "clip-0"]
        runner = Mock()
        runner.infer_batch.side_effect = [[{"id": 0}, {"id": 1}], [{"id": 2}, {"id": 3}]]
        runner.infer.return_value = {"id": 4}
        rows = self.make_cpu_adapter(runner).generate(
            input=requests, key=keys, batch_size=2, jev_base_dir="examples"
        )
        self.assertEqual(runner.infer_batch.call_count, 2)
        for i, call in enumerate(runner.infer_batch.call_args_list):
            self.assertEqual(call.args, (requests[2 * i:2 * i + 2],))
            self.assertEqual(call.kwargs, {"base_dir": "examples"})
        runner.infer.assert_called_once_with(requests[-1], base_dir="examples")
        self.assertEqual(rows, [{"key": k, "decision": {"id": i}} for i, k in enumerate(keys)])

    def test_default_and_legacy_sdk_use_individual_requests(self):
        requests = [{"question_id": "a"}, {"question_id": "b"}]
        for runner, options in [(Mock(), {}), (Mock(spec=["preflight", "infer"]), {"batch_size": 2})]:
            with self.subTest(options=options):
                runner.infer.side_effect = [{"id": 0}, {"id": 1}]
                rows = self.make_cpu_adapter(runner).generate(
                    input=requests, key=["x", "y"], jev_base_dir="samples", **options
                )
                self.assertEqual([row["decision"]["id"] for row in rows], [0, 1])
                self.assertEqual([c.args[0] for c in runner.infer.call_args_list], requests)
                for c in runner.infer.call_args_list:
                    self.assertEqual(c.kwargs, {"base_dir": "samples"})

    def test_malformed_batch_or_worker_failure_cannot_return_partial_results_or_retry(self):
        requests = [{"question_id": "a"}, {"question_id": "b"}]
        for result in [[{}], [{}, {}, {}], RuntimeError("worker failed")]:
            with self.subTest(result=result):
                runner = Mock()
                runner.infer_batch.side_effect = [result]
                model = self.make_cpu_adapter(runner)
                error = RuntimeError if isinstance(result, RuntimeError) else ValueError
                with self.assertRaises(error):
                    model.generate(input=requests, batch_size=2)
                runner.infer_batch.assert_called_once()
                runner.infer.assert_not_called()

    def test_native_device_reaches_preflight_and_each_request(self):
        module = ModuleType("qwen_audio_jev.hf_runner")
        module.JevModel = Mock()
        adapter = tables.model_classes["Qwen-Audio-Jev"]
        request = {"question_id": "language"}
        for device, gpus in [("cpu", 0), ("cuda", 1), ("cuda:0", 1)]:
            with self.subTest(device=device), TemporaryDirectory() as root, patch.dict(
                "sys.modules", {"qwen_audio_jev.hf_runner": module}
            ), patch("torch.cuda.device_count", return_value=1) as count:
                module.JevModel.reset_mock()
                model = adapter(jev_checkpoint=root, jev_work_dir=root, device=device)
                rows, _ = model.inference([request], ["clip"], jev_base_dir=root)
                self.assertEqual([row["key"] for row in rows], ["clip"])
                self.assertEqual([call.kwargs.get("gpus") for call in module.JevModel.call_args_list],
                                 [gpus, gpus])
                module.JevModel.return_value.preflight.assert_called_once_with()
                module.JevModel.return_value.infer.assert_called_once_with(request, base_dir=root)
                if device == "cpu":
                    count.assert_not_called()

    def test_unavailable_cuda_does_not_implicitly_start_cpu_inference(self):
        with TemporaryDirectory() as root, patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "device='cpu'.*Tiny"):
                AutoModel(model="Qwen-Audio-Jev", jev_checkpoint=root,
                          device="cuda:0", disable_update=True)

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
