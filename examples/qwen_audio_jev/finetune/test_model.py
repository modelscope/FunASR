"""Exercise FunASR's model contract with a small CPU network."""
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    import model as module
except ModuleNotFoundError as error:
    if error.name not in {"torch", "qwen_audio_jev", "qwen_audio_jev.training"}:
        raise
    raise unittest.SkipTest("Jev model tests require PyTorch and the Qwen-Audio-Jev training package") from error


class ToyJev(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(variant="tiny")
        self.audio_encoder = nn.Linear(2, 2)
        self.audio_adaptor = nn.Linear(2, 2)
        self.jev_decision_head = nn.ModuleDict({
            "choice": nn.Linear(2, 3), "noul": nn.Linear(2, 1), "score": nn.Linear(2, 4)
        })


class ModelContract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.request = {"task": "choice", "criteria": {"b": None, "a": None}}
        self.rows = [{"request": self.request, "target": key} for key in ("a", "b")]

    def make(self, mode="heads", variant="tiny", **options):
        jev = ToyJev()
        jev.config.variant = variant
        processor = Mock(return_value=torch.tensor([[0.4, -0.1]]))
        def states(model, inputs):
            return model.audio_adaptor(model.audio_encoder(inputs))

        fixture = patch.object(module, "decision_states", side_effect=states)
        fixture.start()
        self.addCleanup(fixture.stop)
        with patch.object(module, "_load_components", return_value=(jev, processor)):
            return module.JevFinetune("checkpoint", "source", active_heads=["choice"], trainable=mode, **options)

    def test_rlcd_validation_and_continued_sampling(self):
        from qwen_audio_jev.training import calibration_loss
        options = {"objective": "rlcd", "sampling_seed": 29}
        model = self.make(**options)
        loss, _, _ = model(rows=self.rows)
        loss.backward()
        self.assertIsNotNone(model.jev.jev_decision_head.choice.weight.grad)
        self.assertIsNone(model.jev.audio_encoder.weight.grad)
        self.assertEqual(model.rlcd_step.item(), 2)
        saved = {name: value.clone() for name, value in model.state_dict().items()}
        model.eval()
        logits = model.logits_for_request(self.request)
        expected = torch.stack([calibration_loss(logits, self.request, row["target"])
                                for row in self.rows]).mean()
        torch.testing.assert_close(model(rows=self.rows)[0], expected)
        self.assertEqual(model.rlcd_step.item(), 2)
        resumed = self.make(**options)
        resumed.load_state_dict(saved)
        torch.testing.assert_close(model.train()(rows=self.rows)[0], resumed(rows=self.rows)[0])
        self.assertEqual(resumed.rlcd_step.item(), 4)

    def test_export_validates_and_removes_only_the_rlcd_counter(self):
        from export import checked_state

        name = "jev_decision_head.choice.weight"
        weight = torch.tensor([0.25])
        current = {name: weight}
        state = {"jev." + name: weight, "rlcd_step": torch.tensor(7)}
        self.assertEqual(checked_state(current, state, "heads", "rlcd"), current)
        with self.assertRaisesRegex(ValueError, "keys"):
            checked_state(current, state, "heads", "sft")
        for bad in (None, torch.tensor(-1), torch.tensor([7]), torch.tensor(7.0)):
            with self.subTest(counter=bad), self.assertRaisesRegex(ValueError, "sampler"):
                checked_state(current, {**state, "rlcd_step": bad}, "heads", "rlcd")

    def test_heads_gradient_and_batch_mean(self):
        model = self.make().train()
        self.assertFalse(model.jev.training)
        logits = model.logits_for_request(self.request)
        reference = F.cross_entropy(logits[:, :2].expand(2, -1), torch.tensor([1, 0]))
        loss, stats, weight = model(rows=self.rows)
        torch.testing.assert_close(loss.squeeze(), reference)
        torch.testing.assert_close(stats["loss"].squeeze(), reference.detach())
        self.assertEqual(weight.item(), 2)
        expected_grad = torch.autograd.grad(reference, model.jev.jev_decision_head.choice.weight)[0]
        loss.backward()
        torch.testing.assert_close(model.jev.jev_decision_head.choice.weight.grad, expected_grad)
        self.assertIsNone(model.jev.audio_encoder.weight.grad)
        self.assertIsNone(model.jev.jev_decision_head.score.weight.grad)

    def test_adaptor_and_all(self):
        for mode, encoder_enabled in (("adaptor", False), ("all", True)):
            with self.subTest(mode=mode):
                model = self.make(mode).train()
                model(rows=self.rows)[0].backward()
                self.assertIsNotNone(model.jev.audio_adaptor.weight.grad)
                self.assertEqual(model.jev.audio_encoder.weight.grad is not None, encoder_enabled)
                model.eval()
                self.assertFalse(model.jev.training)

    def test_invalid_batch_and_base_stream(self):
        model = self.make(variant="base")
        with self.assertRaisesRegex(ValueError, "empty"):
            model(rows=[])
        with self.assertRaisesRegex(ValueError, "Tiny"):
            model.logits_for_request({**self.request, "streaming": True})
        with self.assertRaisesRegex(ValueError, "active_heads"):
            model(rows=[{"request": {"task": "score"}, "target": 1.5}])
        self.assertEqual(model.eval().logits_for_request({"task": "score"}).shape, (1, 4))


class DecisionObjective(unittest.TestCase):
    def test_choice_uses_candidate_order_and_removes_unused_classes(self):
        logits = torch.tensor([[2., 1., 100.]], requires_grad=True)
        loss = module.supervised_loss(logits, {"task": "choice", "criteria": ["z", "a"]}, "a")
        expected = F.cross_entropy(logits[:, :2], torch.tensor([1]))
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        loss.backward()
        self.assertEqual(logits.grad[0, 2].item(), 0.)

    def test_noul_accepts_probability(self):
        logits = torch.tensor([[0.6]], requires_grad=True)
        loss = module.supervised_loss(logits, {"task": "noul"}, 0.25)
        torch.testing.assert_close(loss, F.softplus(logits.squeeze()) - 0.25 * logits.squeeze())
        loss.backward()
        torch.testing.assert_close(logits.grad, logits.detach().sigmoid() - 0.25)

    def test_masked_fractional_score_and_integer_endpoint(self):
        logits = torch.tensor([[2., 5., 4., 16.], [1., 0., 3., 11.]], requires_grad=True)
        request = {"task": "score", "streaming": True, "criteria": ["low", "mid", "high"]}
        loss = module.supervised_loss(logits, request, [-100., 1.25], [0, 1])
        log_p = logits[1, :3].log_softmax(-1)
        torch.testing.assert_close(loss, -(0.75 * log_p[1] + 0.25 * log_p[2]))
        loss.backward()
        torch.testing.assert_close(logits.grad[0], torch.zeros(4))
        self.assertEqual(logits.grad[1, 3].item(), 0.)
        torch.testing.assert_close(logits.grad[1, :3], log_p.detach().exp() - torch.tensor([0., .75, .25]))
        endpoint = module.supervised_loss(logits, request, [-100., 2.], [0, 1])
        torch.testing.assert_close(endpoint, -log_p[2])
        with self.assertRaisesRegex(ValueError, "supervision"):
            module.supervised_loss(logits, request, [1., 1.], [0, 0])


@unittest.skipUnless(os.environ.get("JEV_SOURCE") and os.environ.get("JEV_CHECKPOINT"),
                     "set JEV_SOURCE and JEV_CHECKPOINT for the reference checks")
class ReferenceContracts(unittest.TestCase):
    def test_cpu_check_packs_both_attachments_and_checks_decoded_stream_length(self):
        from train import check_inputs

        processor = module.load_processor(os.environ["JEV_CHECKPOINT"], os.environ["JEV_SOURCE"], 2048)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for name, samples in (("reference.wav", 5120), ("comparison.wav", 10240)):
                with wave.open(str(directory / name), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", ""))
                    wav.writeframes(bytes(2 * samples))
            audio = [str(directory / name) for name in ("reference.wav", "comparison.wav")]
            request = {"task": "score", "question": "Compare the recordings.", "audio": audio,
                       "audio_roles": ["reference", "comparison"], "criteria": ["different", "similar"]}
            row = {"id": "pair", "request": request, "target": 0.5}
            path = directory / "validation.jsonl"

            def check(example):
                return check_inputs({"validation": (path, [example])}, processor)["validation"]

            report = check(row)
            self.assertEqual((report["records"], report["decisions"]), (1, 1))
            processor.max_length = report["max_tokens"] - 1
            for file in audio:
                single = {**request, "audio": [file], "audio_roles": ["input"]}
                self.assertLessEqual(check({**row, "request": single})["max_tokens"], processor.max_length)
            with self.assertRaisesRegex(ValueError, r"validation\.jsonl: validation example 'pair'") as error:
                check(row)
            self.assertIn(f"requires {report['max_tokens']} tokens", str(error.exception))
            self.assertIn(f"max_length is {processor.max_length}", str(error.exception))

            processor.max_length = 2048
            stream = {"task": "noul", "question": "Is speech present?", "audio": audio[:1], "streaming": True}
            self.assertEqual(check({"id": "speech", "request": stream, "target": [0, 0]})["decisions"], 2)
            with self.assertRaisesRegex(ValueError, "Decoded window count 2 differs from target count 1"):
                check({"id": "speech", "request": stream, "target": [0]})

            (directory / "comparison.wav").write_bytes(b"damaged audio")
            with self.assertRaisesRegex(ValueError, r"validation example 'pair'.*audio_1=.*comparison.wav"):
                check(row)

    def test_stereo_resampling_trim_and_checkpoint_mels(self):
        from funasr.frontends.whisper_frontend import WhisperFrontend
        from funasr.utils.load_utils import load_audio

        vendored = Path(os.environ["JEV_SOURCE"]) / "third_party/runtime/FunASR"
        filters = Path(os.environ["JEV_CHECKPOINT"]) / "mel_filters.npz"
        frontend = WhisperFrontend(n_mels=128, do_pad_trim=False, filters_path=str(filters))
        # The reference frontend imports its own minimal package named funasr.
        # Use a fresh CPU interpreter so the two implementations remain independent.
        reference = """
import sys
sys.path.insert(0, sys.argv[1])
import torch
from funasr.utils.load_utils import load_audio
from funasr.frontends.whisper_frontend import WhisperFrontend
frontend = WhisperFrontend(filters_path=sys.argv[2])
waveform = load_audio(sys.argv[3], duration=0.137)
features, lengths = frontend(waveform[None], [len(waveform)])
torch.save((waveform, features, lengths), sys.argv[4])
"""
        with tempfile.TemporaryDirectory() as temporary:
            audio = Path(temporary) / "tone.wav"
            expected = Path(temporary) / "expected.pt"
            phases = torch.arange(6000) * (2 * torch.pi / 22050)
            stereo = torch.stack([(phases * hz).sin() for hz in (330, 550)], dim=1)
            with wave.open(str(audio), "wb") as wav:
                wav.setparams((2, 2, 22050, 0, "NONE", "not compressed"))
                wav.writeframes((stereo * 12000).to(torch.int16).numpy().tobytes())
            subprocess.run(
                [sys.executable, "-c", reference, str(vendored), str(filters), str(audio), str(expected)],
                check=True,
            )
            waveform = load_audio(audio, duration=0.137)
            features, lengths = frontend(waveform[None], [len(waveform)])
            self.assertEqual(len(waveform), int(0.137 * 16000))
            for actual, ref in zip((waveform, features, lengths), torch.load(expected, weights_only=True)):
                torch.testing.assert_close(actual, ref, atol=0, rtol=0)

    def test_real_adaptor_and_backbone_gradients_on_cpu(self):
        from qwen_audio_jev.hf import JevForAudioDecision
        from qwen_audio_jev.protocol import normalize_request

        source = Path(os.environ["JEV_SOURCE"])
        fixtures = source / "tests"
        config_for = runpy.run_path(str(fixtures / "test_hf.py"))["NativeHFTests"].config
        tokenizer = runpy.run_path(str(fixtures / "streaming_fixtures.py"))["aligned_tokenizer"]()
        filters = Path(os.environ["JEV_CHECKPOINT"]) / "mel_filters.npz"
        torch.manual_seed(41)
        with tempfile.TemporaryDirectory() as temporary:
            audio = Path(temporary) / "tone.wav"
            tone = (torch.arange(5120) * (2 * torch.pi * 335 / 16000)).sin()
            with wave.open(str(audio), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes((tone * 17000).to(torch.int16).numpy().tobytes())

            for variant in ("tiny", "base"):
                checkpoint = Path(temporary) / variant
                config = config_for(variant)
                config.audio_config["input_size"] = 128  # Actual frontend with the small HF fixtures.
                JevForAudioDecision(config).save_pretrained(checkpoint)
                tokenizer.save_pretrained(checkpoint)
                shutil.copyfile(filters, checkpoint / filters.name)
                streaming = variant == "tiny"
                request = normalize_request({
                    "task": "score", "question": "How clear is audio_0?", "audio": [str(audio)],
                    "criteria": ["low", "mid", "high"], "streaming": streaming,
                })
                row = {"request": request, "target": 1.25}
                if streaming:
                    row.update(target=[-100, 1.25], supervision_mask=[0, 1])
                for mode in ("adaptor", "all"):
                    with self.subTest(variant=variant, mode=mode):
                        model = module.JevFinetune(
                            checkpoint, source, active_heads=["score"], trainable=mode, seq_length=2048
                        )
                        loss, _, weight = model(rows=[row])
                        loss.backward()
                        self.assertEqual(weight.item(), 1)
                        self.assertTrue(torch.isfinite(loss))
                        for group in ("audio_adaptor", "audio_encoder", "language_model", "jev_decision_head.score"):
                            params = list(model.jev.get_submodule(group).parameters())
                            trainable = mode == "all" or group in ("audio_adaptor", "jev_decision_head.score")
                            self.assertTrue(all(p.requires_grad == trainable for p in params))
                            gradients = [p.grad for p in params if p.grad is not None]
                            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                            self.assertEqual(any(g.abs().max() > 0 for g in gradients), trainable)
                        self.assertIsNone(model.jev.jev_decision_head.noul.weight.grad)
                        before = model.jev.jev_decision_head.score.weight.detach().clone()
                        torch.optim.SGD(model.parameters(), lr=0.1).step()
                        self.assertFalse(torch.equal(before, model.jev.jev_decision_head.score.weight))


if __name__ == "__main__":
    unittest.main()
