"""Exercise the converter without downloading the Qwen tokenizer."""

import json
import os
import runpy
import subprocess
import sys
import wave
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest


EXAMPLE = Path(__file__).parents[1] / "examples/industrial_data_pretraining/fun_asr_nano"
PACKAGE = Path(__file__).parents[1] / "funasr/models/fun_asr_nano"


@pytest.fixture
def audio_request(monkeypatch):
    request = Mock()
    monkeypatch.setattr("urllib.request.urlopen", request)
    return request


@pytest.fixture(params=[EXAMPLE, PACKAGE], ids=["example", "package"])
def convert(tmp_path, monkeypatch, request, audio_request):
    tokenizer = Mock()
    tokenizer.from_pretrained.return_value.tokenize.side_effect = str.split
    modules = {
        "hydra": Mock(main=lambda **kwargs: lambda fn: fn),
        "modelscope": Mock(AutoTokenizer=tokenizer),
        "omegaconf": Mock(DictConfig=dict, ListConfig=list),
        "tqdm": MagicMock(),
    }
    # Restore only the stubs. SoundFile can load NumPy extensions during import.
    with monkeypatch.context() as stubs:
        for name, module in modules.items():
            stubs.setitem(sys.modules, name, module)
        main = runpy.run_path(str(request.param / "tools/scp2jsonl.py"))["main_hydra"]

    def run(scp, text, output="output.jsonl"):
        (tmp_path / "wav.scp").write_text(scp, encoding="utf-8")
        (tmp_path / "text").write_text(text, encoding="utf-8")
        main({
            "scp_file": str(tmp_path / "wav.scp"),
            "transcript_file": str(tmp_path / "text"),
            "jsonl_file": str(tmp_path / output),
            "max_workers": 2,
        })

    return run, tokenizer.from_pretrained


def _wav(path, samples, rate=16000):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, samples, "NONE", ""))
        stream.writeframes(b"\0\0" * samples)
    return path


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_complete_frame_boundaries(tmp_path, convert, rate):
    run, _ = convert
    # The 99th 25 ms window ends at 1.005 s, including a fractional
    # sample boundary at 44.1 kHz.
    boundary = (rate * 1005 + 999) // 1000
    samples = [rate // 100, boundary - 1, boundary, boundary + 1]
    paths = [_wav(tmp_path / f"{n}.wav", n, rate) for n in samples]
    scp = "".join(f"u{i} {path}\n" for i, path in enumerate(paths))
    text = "".join(f"u{i} sample\n" for i in range(len(paths)))
    run(scp, text)
    rows = (tmp_path / "output.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["speech_length"] for row in rows] == [0, 98, 99, 99]


def test_http_prefix_can_be_a_local_filename(tmp_path, monkeypatch, convert, audio_request):
    monkeypatch.chdir(tmp_path)
    wav = _wav(Path("http interview.wav"), 1600)
    run, _ = convert
    run(f"a {wav}", "a hello")
    audio_request.assert_not_called()
    row = json.loads((tmp_path / "output.jsonl").read_text(encoding="utf-8"))
    assert row["speech_length"] == 8
    assert str(wav) in row["messages"][1]["content"]


@pytest.mark.parametrize("url", ["HTTP://example.org/Clip.wav", "https://example.org/Clip.wav"])
@pytest.mark.parametrize("status", [200, 404])
def test_remote_wav_is_closed(tmp_path, convert, audio_request, url, status):
    run, _ = convert
    response = BytesIO(_wav(tmp_path / "clip.wav", 3200).read_bytes())
    response.status = status
    audio_request.return_value = response
    output = tmp_path / "output.jsonl"
    if status == 200:
        run(f"a {url}", "a hello")
        row = json.loads(output.read_text(encoding="utf-8"))
        assert row["speech_length"] == 18
        assert url in row["messages"][1]["content"]
    else:
        output.write_bytes(b"previous")
        with pytest.raises(ValueError, match="not updated"):
            run(f"a {url}", "a hello")
        assert output.read_bytes() == b"previous"
    audio_request.assert_called_once_with(url)
    assert response.closed


def test_join_by_id_preserves_scp_order_and_chatml(tmp_path, convert, capsys):
    run, load = convert
    first = _wav(tmp_path / "file one.wav", 1600)
    second = _wav(tmp_path / "另一个.wav", 3200)
    run(f"b {first}\n \t\na\t{second}\n", "\na 你好\nb\thello world\n")
    load.assert_called_once_with("Qwen/Qwen3-0.6B")
    lines = (tmp_path / "output.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line, path, label, frames, tokens in zip(
        lines, [first, second], ["hello world", "你好"], [8, 18], [2, 1]
    ):
        assert json.loads(line) == {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"语音转写：<|startofspeech|>!{path}<|endofspeech|>"},
                {"role": "assistant", "content": label},
            ],
            "speech_length": frames,
            "text_length": tokens,
        }
    assert "Total lines: 2\n  Successfully processed: 2\n  Failed: 0" in capsys.readouterr().out


@pytest.mark.parametrize(("scp", "text", "error"), [
    ("a one\na two", "a hello", "duplicate.*'a'"),
    ("a one", "a hello\na hi", "duplicate.*'a'"),
    ("a one\nb two", "a hello", "missing.*'b'"),
    ("a one", "a hello\nb hi", "missing.*'b'"),
    ("a one", "b hi", "missing.*'a'"),
    ("a   ", "a hello", "missing value"),
    ("a one", "a", "missing value"),
    ("\n", " ", "no utterances"),
])
def test_invalid_inputs_leave_output_intact(tmp_path, convert, scp, text, error):
    run, load = convert
    output = tmp_path / "output.jsonl"
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match=error):
        run(scp, text)
    load.assert_not_called()
    assert output.read_bytes() == b"previous"


def test_partial_audio_failure_does_not_publish(tmp_path, convert, capsys):
    run, _ = convert
    wav = _wav(tmp_path / "one.wav", 1600)
    output = tmp_path / "output.jsonl"
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match="not updated"):
        run(f"a {wav}\nb {tmp_path / 'missing.wav'}", "a first\nb second")
    assert "Successfully processed: 1\n  Failed: 1" in capsys.readouterr().out
    assert output.read_bytes() == b"previous"
    assert {p.name for p in tmp_path.iterdir()} == {"one.wav", "output.jsonl", "wav.scp", "text"}


def test_output_cannot_replace_input(tmp_path, convert):
    run, load = convert
    with pytest.raises(ValueError, match="must differ"):
        run("a one", "a hello", output="text")
    load.assert_not_called()
    assert (tmp_path / "text").read_text() == "a hello"


def test_bundled_labels_match_even_when_reordered(tmp_path, convert):
    run, _ = convert
    data = EXAMPLE / "data"
    labels = (data / "train_text.txt").read_text(encoding="utf-8").splitlines()
    keys = [line.split()[0] for line in (data / "train_wav.scp").read_text().splitlines()]
    expected = dict(line.split(maxsplit=1) for line in labels)
    wav = _wav(tmp_path / "sample.wav", 1600)
    run("\n".join(f"{key} {wav}" for key in keys), "\n\n" + "\n".join(reversed(labels)))
    rows = (tmp_path / "output.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["messages"][2]["content"] for row in rows] == [
        expected[key] for key in keys
    ]


@pytest.mark.skipif(os.name != "posix", reason="Requires the Bash training launchers")
@pytest.mark.parametrize(("script", "folder"), [
    ("finetune.sh", "outputs"),
    ("lora_finetune.sh", "outputs_lora"),
])
@pytest.mark.parametrize("custom", [False, True])
def test_training_manifest_paths(tmp_path, script, folder, custom):
    for command in ("funasr-train-ds", "torchrun"):
        stub = tmp_path / command
        stub.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
        stub.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    if custom:
        env.update(TRAIN_DATA="custom train.jsonl", VAL_DATA="custom val.jsonl")
    subprocess.run(["bash", str(EXAMPLE / script)], cwd=tmp_path, env=env, check=True)
    arguments = (tmp_path / folder / "log.txt").read_text().splitlines()
    train = env.get("TRAIN_DATA", tmp_path / "data/train_example.jsonl")
    val = env.get("VAL_DATA", tmp_path / "data/val_example.jsonl")
    assert f"++train_data_set_list={train}" in arguments
    assert f"++valid_data_set_list={val}" in arguments
