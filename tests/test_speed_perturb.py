"""Speed perturbation must work without torchaudio.sox_effects, removed in torchaudio 2.9."""

import pytest
import torch

torchaudio = pytest.importorskip("torchaudio")

from funasr.datasets.audio_datasets.preprocessor import SpeechPreprocessSpeedPerturb

FS = 16000


@pytest.mark.parametrize("speed", [0.9, 1.0, 1.1])
def test_speed_scales_duration_and_pitch(monkeypatch, speed):
    monkeypatch.delattr(torchaudio, "sox_effects", raising=False)
    tone = torch.sin(2 * torch.pi * 1000 * torch.arange(FS) / FS)

    output = SpeechPreprocessSpeedPerturb([speed])(tone, fs=FS)

    assert output.ndim == 1
    assert abs(len(output) - FS / speed) <= 1
    peak = torch.fft.rfft(output, n=FS).abs().argmax().item()
    assert abs(peak - 1000 * speed) <= 1
    # The level away from the edges does not change.
    assert output[1000:-1000].abs().max().item() == pytest.approx(1.0, abs=0.01)
