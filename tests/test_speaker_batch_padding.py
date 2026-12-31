from types import SimpleNamespace

import numpy as np
import pytest
import torch

from funasr.models.campplus.model import CAMPPlus
from funasr.models.eres2net.model import ERes2NetV2SV


@pytest.mark.parametrize("model", [CAMPPlus, ERes2NetV2SV])
def test_speaker_embeddings_match_individual_clips(model):
    rng = np.random.default_rng(42)
    clips = [rng.standard_normal(n).astype(np.float32) for n in (4000, 8000, 4000)]
    batches = []

    def pool(features):
        batches.append(len(features))
        return features.square().mean(dim=1)

    def embed(audio):
        results, _ = model.inference(SimpleNamespace(forward=pool), audio, device="cpu")
        assert len(results) == 1
        return results[0]["spk_embedding"]

    expected = torch.cat([embed([clip]) for clip in clips])
    torch.testing.assert_close(embed(clips), expected)
    # Equal-length diarization windows should still use one forward pass.
    batches.clear()
    torch.testing.assert_close(embed(clips[::2]), expected[::2])
    assert batches == [2]


def test_campplus_frame_output_pads_after_inference():
    rng = np.random.default_rng(42)
    clips = [rng.standard_normal(n).astype(np.float32) for n in (8000, 4000)]
    model = SimpleNamespace(forward=lambda features: features[:, ::2] + 1)

    def embed(audio):
        results, _ = CAMPPlus.inference(model, audio, device="cpu")
        return results[0]["spk_embedding"]

    frames = [embed([clip])[0] for clip in clips]
    expected = torch.nn.utils.rnn.pad_sequence(frames, batch_first=True)
    torch.testing.assert_close(embed(clips), expected)
