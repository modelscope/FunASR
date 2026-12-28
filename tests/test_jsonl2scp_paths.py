import os

import pytest

from funasr.datasets.audio_datasets.jsonl2scp import gen_scp_from_jsonl


@pytest.mark.parametrize("alias", ["input_wav", "input_text", "outputs", "hard_link"])
def test_overlapping_paths_do_not_truncate_input_or_outputs(tmp_path, alias):
    source = tmp_path / "data.jsonl"
    wav = tmp_path / "wav.scp"
    text = tmp_path / "text"
    source.write_text('{"key":"a","source":"a.wav","target":"hello"}\n', encoding="utf-8")
    if alias == "input_wav":
        wav = source
    elif alias == "input_text":
        text = source
    elif alias == "outputs":
        text = wav
    else:
        try:
            os.link(source, text)
        except OSError:
            pytest.skip("Hard links unavailable")
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(ValueError, match="distinct"):
        gen_scp_from_jsonl(source, ["source", "target"], wav, text)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before
