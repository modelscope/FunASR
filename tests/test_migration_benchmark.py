import argparse
import unittest

from examples.migration.benchmark_funasr import markdown_summary


class MigrationBenchmarkTest(unittest.TestCase):
    def test_aggregate_speed_only_counts_files_with_known_duration(self):
        args = argparse.Namespace(
            input="samples",
            model="test",
            device="cpu",
            vad_model="none",
            spk_model="",
            language="auto",
            batch_size=1,
            metadata=[],
        )
        rows = [
            {"input": "a.wav", "duration_seconds": 10.56, "elapsed_seconds": 0.5},
            {"input": "b.m4a", "duration_seconds": None, "elapsed_seconds": 0.5},
        ]

        summary = markdown_summary(rows, args, model_load_seconds=0)

        self.assertIn("Successful: `2`", summary)
        self.assertIn("Inference seconds: `1.000`", summary)
        self.assertIn("Aggregate realtime factor: `21.120x`", summary)
