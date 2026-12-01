"""Check Base/all preflight without allocating model weights or using a GPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from capacity import check_base_all_capacity, expert_training_bytes


class FullParameterCapacity(unittest.TestCase):
    def test_lower_bound_and_modes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            header = {
                "language_model.model.layers.1.mlp.experts.gate_up_proj": {
                    "dtype": "BF16", "shape": [256, 1024, 2048],
                },
                "language_model.model.layers.1.mlp.experts.down_proj": {
                    "dtype": "BF16", "shape": [256, 2048, 512],
                },
                "language_model.model.layers.1.mlp.gate.weight": {
                    "dtype": "BF16", "shape": [256, 2048],
                },
            }
            raw = json.dumps(header).encode()
            shard = "model.safetensors"
            (root / shard).write_bytes(len(raw).to_bytes(8, "little") + raw)
            bound = 6 * 1024**3  # One packed layer and its dense gradients and moments.
            self.assertEqual(expert_training_bytes(root), bound)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": dict.fromkeys(header, shard)})
            )
            self.assertEqual(expert_training_bytes(root), bound)
            with patch("capacity._gpu_total_memory", return_value=bound - 1):
                with self.assertRaisesRegex(ValueError, "at least 6.00 GiB"):
                    check_base_all_capacity(root, "qwen-audio-3.1-jev", "all")
            with patch("capacity._gpu_total_memory", return_value=bound):
                check_base_all_capacity(root, "base", "all")

        # Other modes and variants must not touch CUDA or inspect any shards.
        with patch("capacity._gpu_total_memory", side_effect=AssertionError):
            check_base_all_capacity(None, "tiny", "all")
            check_base_all_capacity(None, "qwen-audio-3.1-jev", "adaptor")


if __name__ == "__main__":
    unittest.main()
