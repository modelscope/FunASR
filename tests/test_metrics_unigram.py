import importlib.util
import json
from pathlib import Path

import numpy as np


def _load_metrics_common():
    path = Path(__file__).resolve().parents[1] / "funasr" / "metrics" / "common.py"
    spec = importlib.util.spec_from_file_location("metrics_common", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unigram_counts_each_token_occurrence_and_one_eos_per_utterance(tmp_path):
    data = {
        "utts": {
            "u1": {"output": [{"tokenid": "1 2 1 1"}]},
            "u2": {"output": [{"tokenid": "2 0"}]},
            "u3": {"output": [{"tokenid": ""}]},
        }
    }
    transcript = tmp_path / "train.json"
    transcript.write_text(json.dumps(data), encoding="utf-8")

    dist = _load_metrics_common().label_smoothing_dist(5, "unigram", str(transcript))

    # Blank is excluded, token 3 is unseen and floored to one, and u3 still has EOS.
    np.testing.assert_allclose(dist, np.array([0, 3, 2, 1, 3]) / 9)


def test_unigram_does_not_depend_on_transcript_filename(tmp_path):
    common = _load_metrics_common()
    data = {"utts": {"u1": {"output": [{"tokenid": "1 2"}]}}}
    short = tmp_path / "a.json"
    long = tmp_path / "training-transcripts.json"
    for path in (short, long):
        path.write_text(json.dumps(data), encoding="utf-8")

    np.testing.assert_array_equal(
        common.label_smoothing_dist(4, "unigram", str(short)),
        common.label_smoothing_dist(4, "unigram", str(long)),
    )
