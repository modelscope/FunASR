import json

import numpy as np
import soundfile

import funasr
from funasr.datasets.audio_datasets.sensevoice2jsonl import gen_jsonl_from_wav_text_list


def test_default_data_types_include_inferred_labels(tmp_path, monkeypatch):
    wav = tmp_path / "utt.wav"
    soundfile.write(wav, np.zeros(1600, dtype="float32"), 16000)
    scp = tmp_path / "wav.scp"
    scp.write_text(f"utt {wav}\n", encoding="utf-8")
    text = tmp_path / "text.txt"
    text.write_text("utt 안녕하세요.\n", encoding="utf-8")
    out = tmp_path / "train.jsonl"

    class LocalModel:
        def generate(self, input, **kwargs):
            assert input == str(wav)
            return [{"text": "<|ko|><|NEUTRAL|><|Speech|><|withitn|>안녕."}]

    monkeypatch.setattr(funasr, "AutoModel", lambda model: LocalModel())
    gen_jsonl_from_wav_text_list([scp, text], jsonl_file_out=str(out))

    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["key"] == "utt"
    assert row["source"] == str(wav)
    assert row["target"] == "안녕하세요."
    assert row["text_language"] == "<|ko|>"
    assert row["emo_target"] == "<|NEUTRAL|>"
    assert row["event_target"] == "<|Speech|>"
