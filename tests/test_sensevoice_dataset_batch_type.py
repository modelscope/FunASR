"""SenseVoice fine-tuning trains on the listed recordings, whatever the batch type is."""

import json
import wave

import numpy as np
import pytest

import funasr  # noqa: F401  registers IndexDSJsonl
from funasr.datasets.sense_voice_datasets.datasets import SenseVoiceCTCDataset, SenseVoiceDataset
from funasr.frontends.wav_frontend import WavFrontend


class Tokenizer:
    def encode(self, text, **kwargs):
        return [0] * len(text)


@pytest.mark.parametrize("dataset_class", [SenseVoiceDataset, SenseVoiceCTCDataset])
@pytest.mark.parametrize(
    "conf",
    [
        {"batch_type": "token", "batch_size": 6000},
        {"batch_type": "example", "batch_size": 2},
        {"batch_size": 2},  # the batch sampler counts examples by default
    ],
    ids=["token", "example", "default"],
)
def test_batch_holds_the_listed_recordings(tmp_path, dataset_class, conf):
    manifest = tmp_path / "train.jsonl"
    with manifest.open("w", encoding="utf-8") as lines:
        for seconds in (1, 2):
            source = tmp_path / f"{seconds}.wav"
            with wave.open(str(source), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(np.arange(16000 * seconds, dtype=np.int16).tobytes())
            lines.write(json.dumps({"source": str(source), "target": "hello"}) + "\n")
    dataset = dataset_class(
        str(manifest),
        index_ds="IndexDSJsonl",
        frontend=WavFrontend(lfr_m=7, lfr_n=6),
        tokenizer=Tokenizer(),
        **conf,
    )

    batch = dataset.collator([dataset[0], dataset[1]])

    # 1 s and 2 s are 98 and 198 fbank frames, which LFR reduces to 17 and 33.
    assert batch["speech_lengths"].tolist() == [[17], [33]]
    assert batch["speech"].shape == (2, 33, 560)
