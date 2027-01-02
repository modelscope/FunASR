"""Blank lines in a training manifest, or in a list of manifests, are not samples."""

import json

import pytest

import funasr  # noqa: F401  registers the index classes
from funasr.datasets.audio_datasets.jsonl2scp import gen_scp_from_jsonl
from funasr.datasets.audio_datasets.update_jsonl import update_wav_len
from funasr.register import tables


CHAT = {
    "messages": [
        {"role": "user", "content": "<|startofspeech|>!a.wav<|endofspeech|>"},
        {"role": "assistant", "content": "hello"},
    ],
    "speech_length": 100,
    "text_length": 2,
}


@pytest.mark.parametrize(
    "name, sample",
    [
        ("IndexDSJsonl", {"source": "a.wav", "target": "hello"}),
        ("OpenAIIndexDSJsonl", CHAT),
        ("FunASR", CHAT),
    ],
)
def test_blank_lines_are_skipped(tmp_path, name, sample):
    index_class = tables.index_ds_classes.get(name)
    manifests = []
    for i in range(3):
        manifest = tmp_path / f"{i}.jsonl"
        manifest.write_text(json.dumps(sample) + "\n\n", encoding="utf-8")
        manifests.append(str(manifest))
    listing = tmp_path / "train.list"
    listing.write_text("\n\n".join(manifests) + "\n\n", encoding="utf-8")

    assert len(index_class(manifests[0])) == 1
    # Each of the three splits gets one manifest.
    splits = [index_class(str(listing), data_split_num=3, data_split_i=i) for i in range(3)]
    assert [len(split) for split in splits] == [1, 1, 1]


def test_jsonl2scp_skips_blank_lines(tmp_path):
    samples = [{"key": key, "source": f"{key}.wav", "target": "hello"} for key in "ab"]
    manifest, wav_scp, text = (tmp_path / name for name in ("a.jsonl", "wav.scp", "text.txt"))
    manifest.write_text("\n\n".join(map(json.dumps, samples)) + "\n\n", encoding="utf-8")

    gen_scp_from_jsonl(str(manifest), ("source", "target"), str(wav_scp), str(text))

    assert wav_scp.read_text(encoding="utf-8").split() == ["a", "a.wav", "b", "b.wav"]


def test_update_wav_len_skips_blank_lines(tmp_path):
    manifest, listing = tmp_path / "a.jsonl", tmp_path / "train.list"
    manifest.write_text(json.dumps({"source": "a.wav", "source_len": 1}) + "\n", encoding="utf-8")
    listing.write_text(f"{manifest}\n\n", encoding="utf-8")

    update_wav_len(str(listing), str(tmp_path / "out"))

    assert [path.name for path in (tmp_path / "out").iterdir()] == ["a.jsonl"]
