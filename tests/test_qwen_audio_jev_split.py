import importlib.util
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np
import torch


class JevSplitTests(unittest.TestCase):
    def test_float_pcm_keeps_resolution_and_trims_after_resampling(self):
        from funasr.utils.load_utils import load_audio

        if shutil.which("ffmpeg") is None:
            self.skipTest("requires FFmpeg")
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
