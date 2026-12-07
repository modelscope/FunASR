import importlib.util
import json
import shutil
import sys
from unittest.mock import Mock, patch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np
import torch


class JevSplitTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA BF16 projections")
    def test_single_marker_head_bias_rounding(self):
        from funasr.models.qwen_audio_jev.vllm_heads import SingleMarkerProjection

        generator = torch.Generator().manual_seed(93)
        hidden = torch.randn(1, 1024, generator=generator).bfloat16().cuda()
        for width, round_first in [(64, False), (10, True)]:
            linear = torch.nn.Linear(1024, width).bfloat16().cuda()
            with torch.no_grad():
                linear.weight.copy_(torch.randn(width, 1024, generator=generator) * .01)
                linear.bias.copy_(torch.randn(width, generator=generator) * .03)
            head = SingleMarkerProjection(linear, round_before_bias=round_first)
            with torch.inference_mode():
                acc = torch.mm(hidden, linear.weight.t(), out_dtype=torch.float32)
                expected = ((acc.bfloat16() if round_first else acc) + linear.bias).bfloat16()
                for markers in (hidden, hidden.unsqueeze(0)):
                    self.assertTrue(torch.equal(head(markers).reshape_as(expected), expected))
                stream = hidden.unsqueeze(0).expand(1, 3, -1).contiguous()
                self.assertTrue(torch.equal(head(stream), linear(stream)))

    def test_audio_decoder_prefers_path_and_can_use_optional_binary(self):
        from funasr.utils import load_utils

        samples = np.array([0.25, -0.25], dtype="<f4")
        provider = Mock()
        provider.get_ffmpeg_exe.return_value = "/optional/bin/ffmpeg"
        for system in ("/system/bin/ffmpeg", None):
            with self.subTest(system=system), patch("shutil.which", return_value=system), \
                    patch.dict(sys.modules, {"imageio_ffmpeg": provider}), \
                    patch.object(load_utils, "run", return_value=Mock(stdout=samples.tobytes())) as run:
                actual = load_utils.load_audio("recording.flac")
                self.assertTrue(torch.equal(actual, torch.from_numpy(samples)))
                command = run.call_args.args[0]
                if system:
                    self.assertIn(command[0], ("ffmpeg", system))
                    provider.get_ffmpeg_exe.assert_not_called()
                else:
                    self.assertEqual(command[0], "/optional/bin/ffmpeg")
                    provider.get_ffmpeg_exe.assert_called_once_with()

    def test_missing_optional_decoder_reports_input(self):
        from funasr.utils import load_utils

        with patch("shutil.which", return_value=None), \
                patch.dict(sys.modules, {"imageio_ffmpeg": None}), \
                patch.object(load_utils, "run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(ValueError, "FFmpeg could not decode audio file recording.flac"):
                load_utils.load_audio("recording.flac")

    def test_float_pcm_keeps_resolution_and_trims_after_resampling(self):
        from funasr.utils.load_utils import load_audio

        if shutil.which("ffmpeg") is None and importlib.util.find_spec("imageio_ffmpeg") is None:
            self.skipTest("requires system FFmpeg or imageio-ffmpeg")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.wav"
            samples = np.array([1, -1, 15, -15, 128, -128, 255, -255], dtype="<i4")
            with wave.open(str(path), "wb") as output:
                output.setparams((1, 4, 16000, 0, "NONE", ""))
                output.writeframes(samples.tobytes())
            expected = torch.tensor(samples.copy(), dtype=torch.float32) / (2 ** 31)
            self.assertTrue(torch.equal(load_audio(path), expected))
            self.assertTrue(torch.equal(load_audio(path, duration=4 / 16000), expected[:4]))

    @unittest.skipUnless(importlib.util.find_spec("qwen_audio_jev"), "requires the optional Jev SDK")
    def test_split_cache_concurrent_publish_and_repair(self):
        from safetensors.torch import load_file, save_file
        from funasr.models.qwen_audio_jev.split_jev import prepare_jev_backbone

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for variant, prefix, model_type in [
                ("tiny", "language_model.", "qwen3_5_text"),
                ("base", "language_model.model.", "qwen3_5_moe_text"),
            ]:
                with self.subTest(variant=variant):
                    model = folder / variant
                    model.mkdir()
                    text = {"model_type": model_type, "hidden_size": 2, "vocab_size": 3}
                    config = {"model_type": "qwen_audio_jev", "variant": variant, "text_config": text}
                    (model / "config.json").write_text(json.dumps(config))
                    (model / "tokenizer_config.json").write_text("{}")
                    source = {prefix + "embed_tokens.weight": torch.arange(6).reshape(3, 2).bfloat16(),
                              prefix + "norm.weight": torch.ones(2), "audio_encoder.conv.weight": torch.ones(1)}
                    for name, count in [("choice", 64), ("noul", 1), ("score", 10)]:
                        source["jev_decision_head." + name + ".weight"] = torch.zeros(count, 2)
                        source["jev_decision_head." + name + ".bias"] = torch.zeros(count)
                    save_file(source, model / "model.safetensors")
                    cache = folder / "cache"
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        paths = list(pool.map(lambda _: prepare_jev_backbone(model, cache_dir=cache), range(2)))
                    self.assertEqual(paths[0], paths[1])
                    index = json.loads((paths[0] / "model.safetensors.index.json").read_bytes())["weight_map"]
                    self.assertEqual(set(index), {"model.embed_tokens.weight", "model.norm.weight"})
                    shard = paths[0] / index["model.embed_tokens.weight"]
                    self.assertTrue(torch.equal(load_file(shard)["model.embed_tokens.weight"],
                                                source[prefix + "embed_tokens.weight"]))
                    before = shard.stat().st_mtime_ns
                    self.assertEqual(prepare_jev_backbone(model, cache_dir=cache), paths[0])
                    self.assertEqual(shard.stat().st_mtime_ns, before)
                    shard.unlink()
                    (paths[0] / "split.json").write_text("partial")
                    self.assertEqual(prepare_jev_backbone(model, cache_dir=cache), paths[0])
                    self.assertTrue(shard.is_file())
                    with self.assertRaisesRegex(ValueError, "outside"):
                        prepare_jev_backbone(model, cache_dir=model / "cache")
