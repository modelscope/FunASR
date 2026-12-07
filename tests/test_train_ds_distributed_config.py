import os
import unittest
from unittest.mock import Mock, patch

import torch

from funasr.bin import train_ds

from funasr.bin.train_ds import _resolve_distributed_config


class TestDistributedConfig(unittest.TestCase):
    def test_batches_keep_explicit_cpu_and_default_gpu_uses_local_rank(self):
        class OptimizerReached(Exception):
            pass

        for requested_device, expected in (("cpu", "cpu"), ("cuda", 0)):
            with self.subTest(device=requested_device):
                def build_model(**config):
                    return Mock(model=torch.nn.Linear(1, 1),
                                kwargs=dict(config, tokenizer=None, frontend=None))

                def build_trainer(**config):
                    trainer = Mock(device=config["device"])
                    def check_devices(model, **kwargs):
                        self.assertEqual(trainer.device, expected)
                        self.assertEqual(kwargs["device"], expected)
                        raise OptimizerReached
                    trainer.warp_optim_scheduler.side_effect = check_devices
                    return trainer

                with patch.dict(os.environ, RANK="0", LOCAL_RANK="0", WORLD_SIZE="1"), \
                     patch.object(train_ds, "AutoModel", side_effect=build_model), \
                     patch.object(train_ds, "Trainer", side_effect=build_trainer), \
                     patch.object(train_ds, "prepare_model_dir"), \
                     self.assertRaises(OptimizerReached):
                    train_ds.main(model="test", device=requested_device)

    def test_nested_train_conf_is_supported(self):
        use_ddp, use_fsdp, use_deepspeed, config, trainer_conf = (
            _resolve_distributed_config(
                {
                    "train_conf": {
                        "use_deepspeed": True,
                        "deepspeed_config": "nested_ds.json",
                        "log_interval": 10,
                    }
                },
                world_size=2,
            )
        )

        self.assertFalse(use_ddp)
        self.assertFalse(use_fsdp)
        self.assertTrue(use_deepspeed)
        self.assertEqual(config, "nested_ds.json")
        self.assertEqual(trainer_conf, {"log_interval": 10})

    def test_top_level_values_override_train_conf(self):
        use_ddp, use_fsdp, use_deepspeed, config, trainer_conf = (
            _resolve_distributed_config(
                {
                    "use_deepspeed": False,
                    "deepspeed_config": "top_level_ds.json",
                    "train_conf": {
                        "use_deepspeed": True,
                        "deepspeed_config": "nested_ds.json",
                        "use_ddp": True,
                        "log_interval": 10,
                    },
                },
                world_size=2,
            )
        )

        self.assertTrue(use_ddp)
        self.assertFalse(use_fsdp)
        self.assertFalse(use_deepspeed)
        self.assertEqual(config, "top_level_ds.json")
        self.assertEqual(trainer_conf, {"log_interval": 10})

    def test_deepspeed_and_fsdp_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "cannot be enabled"):
            _resolve_distributed_config(
                {
                    "use_deepspeed": True,
                    "train_conf": {"use_fsdp": True},
                },
                world_size=2,
            )


if __name__ == "__main__":
    unittest.main()
