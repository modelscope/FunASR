"""Regression tests for skipping blank lines in SCP manifest conversion tools."""

import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

_OPTIONAL_DEPS = ("torch", "hydra", "omegaconf", "librosa", "tqdm")


def _load_scp_module(module_name: str):
    if all(importlib.util.find_spec(dep) is not None for dep in _OPTIONAL_DEPS):
        return importlib.import_module(f"funasr.datasets.audio_datasets.{module_name}")

    stubs = {}
    if importlib.util.find_spec("torch") is None:
        torch_mod = types.ModuleType("torch")
        torch_mod.__path__ = []
        dist_mod = types.ModuleType("torch.distributed")
        torch_mod.distributed = dist_mod
        stubs["torch"] = torch_mod
        stubs["torch.distributed"] = dist_mod
    if importlib.util.find_spec("hydra") is None:
        hydra_mod = types.ModuleType("hydra")
        hydra_mod.main = lambda *args, **kwargs: (lambda fn: fn)
        stubs["hydra"] = hydra_mod
    if importlib.util.find_spec("omegaconf") is None:
        omega_mod = types.ModuleType("omegaconf")
        omega_mod.DictConfig = dict
        omega_mod.OmegaConf = types.SimpleNamespace(to_container=lambda cfg, resolve=True: cfg)
        stubs["omegaconf"] = omega_mod
    if importlib.util.find_spec("librosa") is None:
        librosa_mod = types.ModuleType("librosa")
        librosa_mod.load = lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unexpected librosa.load call")
        )
        stubs["librosa"] = librosa_mod
    if importlib.util.find_spec("tqdm") is None:
        tqdm_mod = types.ModuleType("tqdm")
        tqdm_mod.tqdm = lambda *args, **kwargs: types.SimpleNamespace(
            update=lambda *a, **kw: None,
            set_description=lambda *a, **kw: None,
        )
        stubs["tqdm"] = tqdm_mod

    module_path = (
        Path(__file__).resolve().parents[1]
        / "funasr"
        / "datasets"
        / "audio_datasets"
        / f"{module_name}.py"
    )
    spec = importlib.util.spec_from_file_location(f"_test_{module_name}", module_path)
    module = importlib.util.module_from_spec(spec)
    inserted = []
    for key, stub in stubs.items():
        if key not in sys.modules:
            sys.modules[key] = stub
            inserted.append(key)
    try:
        spec.loader.exec_module(module)
    finally:
        for key in inserted:
            sys.modules.pop(key, None)
    return module


@pytest.mark.parametrize("module_name", ["scp2jsonl", "scp2len"])
def test_parse_context_length_skips_blank_and_whitespace_lines(module_name):
    module = _load_scp_module(module_name)
    data_list = [
        "\n",
        "utt1 hello world\n",
        "   \n",
        "\t  \r\n",
        "utt2 你好世界\n",
        "",
        "utt3\n",
        "  utt4   \n",
        "\n",
    ]

    result = module.parse_context_length(data_list, "target")

    assert result == {
        "utt1": {"target": "hello world", "target_len": 2},
        "utt2": {"target": "你好世界", "target_len": 4},
        "utt3": {"target": "", "target_len": 0},
        "utt4": {"target": "", "target_len": 0},
    }


@pytest.mark.parametrize("module_name", ["scp2jsonl", "scp2len", "sensevoice2jsonl"])
def test_parse_context_length_preserves_audio_length_with_blank_lines(
    module_name, tmp_path, monkeypatch
):
    module = _load_scp_module(module_name)
    wav1 = tmp_path / "utt1.wav"
    wav2 = tmp_path / "utt2.wav"
    wav1.write_bytes(b"")
    wav2.write_bytes(b"")

    durations = {
        str(wav1): [0.0] * 1600,  # 100 ms -> 10 frames
        str(wav2): [0.0] * 4800,  # 300 ms -> 30 frames
    }
    loaded = []

    def fake_load(path, sr=16000):
        loaded.append((path, sr))
        return durations[path], sr

    monkeypatch.setattr(module.librosa, "load", fake_load)

    result = module.parse_context_length(
        ["\n", f"utt1 {wav1}\n", "   \n", f"utt2 {wav2}\n", "\t\n"],
        "source",
    )

    assert result == {
        "utt1": {"source": str(wav1), "source_len": 10},
        "utt2": {"source": str(wav2), "source_len": 30},
    }
    assert loaded == [(str(wav1), 16000), (str(wav2), 16000)]


@pytest.mark.parametrize("module_name", ["scp2jsonl", "sensevoice2jsonl"])
def test_transcript_matching_a_local_path_is_not_loaded_as_audio(
    module_name, tmp_path, monkeypatch
):
    module = _load_scp_module(module_name)
    # e.g. Speech Commands keeps the recordings of "yes" in a directory named "yes".
    (tmp_path / "yes").mkdir()
    monkeypatch.chdir(tmp_path)

    def fail_load(path, sr=16000):
        raise AssertionError(f"transcript opened as audio: {path}")

    monkeypatch.setattr(module.librosa, "load", fail_load)

    result = module.parse_context_length(["utt1 yes\n"], "target")

    assert list(result) == ["utt1"]
    assert result["utt1"]["target"] == "yes"
    assert result["utt1"]["target_len"] == 3


def test_parse_context_length_preserves_source_key_only_behavior():
    scp2jsonl = _load_scp_module("scp2jsonl")
    scp2len = _load_scp_module("scp2len")

    assert scp2jsonl.parse_context_length(["\n", "utt_only\n", "   \n"], "source") == {}
    assert scp2len.parse_context_length(["\n", "utt_only\n", "   \n"], "source") == {
        "utt_only": {"source": "", "source_len": 0}
    }


def test_gen_jsonl_and_len_skip_blank_lines(tmp_path, monkeypatch):
    scp2jsonl = _load_scp_module("scp2jsonl")
    scp2len = _load_scp_module("scp2len")

    wav = tmp_path / "utt1.wav"
    wav.write_bytes(b"")
    wav_scp = tmp_path / "wav.scp"
    wav_scp.write_text(f"\nutt1 {wav}\n   \n", encoding="utf-8")
    text_scp = tmp_path / "text.txt"
    text_scp.write_text("\nutt1 hello world\n\t\n", encoding="utf-8")

    monkeypatch.setattr(scp2jsonl.librosa, "load", lambda path, sr=16000: ([0.0] * 1600, sr))
    monkeypatch.setattr(scp2len.librosa, "load", lambda path, sr=16000: ([0.0] * 1600, sr))

    jsonl_out = tmp_path / "train.jsonl"
    scp2jsonl.gen_jsonl_from_wav_text_list(
        [str(wav_scp), str(text_scp)],
        ("source", "target"),
        jsonl_file_out=str(jsonl_out),
    )
    rows = [json.loads(line) for line in jsonl_out.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {
            "key": "utt1",
            "source": str(wav),
            "source_len": 10,
            "target": "hello world",
            "target_len": 2,
        }
    ]

    len_out = tmp_path / "wav_len.txt"
    scp2len.gen_jsonl_from_wav_text_list(
        str(wav_scp),
        ("source",),
        jsonl_file_out=str(len_out),
    )
    assert len_out.read_text(encoding="utf-8") == "utt1 10\n"


@pytest.mark.parametrize("module_name", ["scp2jsonl", "scp2len", "sensevoice2jsonl"])
def test_parallel_chunks_preserve_scp_order_and_last_value(module_name, tmp_path, monkeypatch):
    module = _load_scp_module(module_name)
    short = tmp_path / "short.wav"
    long = tmp_path / "long.wav"
    short.touch()
    long.touch()

    def load(path, sr):
        return [0.0] * (3200 if Path(path) == long else 1600), sr

    monkeypatch.setattr(module.librosa, "load", load)
    scp = tmp_path / "wav.scp"
    # The second occurrence of z is in the other worker's chunk.
    scp.write_text(f"z {short}\na {short}\nz {long}\nb {short}\n", encoding="utf-8")
    labels = {
        "target": "text",
        "text_language": "<|en|>",
        "emo_target": "<|NEUTRAL|>",
        "event_target": "<|Speech|>",
    }
    paths = [scp]
    for name, value in labels.items():
        path = tmp_path / name
        path.write_text("".join(f"{key} {value}\n" for key in ("z", "a", "b")), encoding="utf-8")
        paths.append(path)

    monkeypatch.setattr(module.os, "cpu_count", lambda: 2)
    # Force one legal completion order without sleeps or reliance on thread timing.
    monkeypatch.setattr(module.concurrent.futures, "as_completed", reversed)
    output = tmp_path / "manifest"
    if module_name == "scp2len":
        module.gen_jsonl_from_wav_text_list(scp, jsonl_file_out=output)
        assert output.read_text(encoding="utf-8") == "z 20\na 10\nb 10\n"
    else:
        module.gen_jsonl_from_wav_text_list(paths, ["source", *labels], jsonl_file_out=output)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        assert [row["key"] for row in rows] == ["z", "a", "b"]
        assert rows[0]["source"] == str(long)
        assert rows[0]["source_len"] == 20


@pytest.mark.parametrize("ncpu", [1, 2])
def test_update_jsonl_in_place_keeps_every_row(ncpu, tmp_path, monkeypatch):
    module = _load_scp_module("update_jsonl")
    monkeypatch.setattr(module, "tqdm", lambda items: items)
    monkeypatch.setattr(module.librosa, "load", lambda path, sr: ([0.0] * 1600, sr))
    wav = tmp_path / "a.wav"
    wav.touch()
    rows = [
        {"key": "local", "source": str(wav), "source_len": 1, "target": "a"},
        {"key": "remote", "source": "https://example.com/b.wav", "source_len": 7, "target": "b"},
        {"key": "no_len", "source": str(wav), "target": "c"},
    ]
    manifest = tmp_path / "train.jsonl"
    # Earlier versions of the tool left a blank line after each row without local audio.
    manifest.write_text("\n\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    manifest_list = tmp_path / "jsonl.list"
    manifest_list.write_text(f"{manifest}\n", encoding="utf-8")

    module.update_wav_len(str(manifest_list), str(tmp_path), ncpu)

    updated = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert updated == [{**rows[0], "source_len": 10}, rows[1], {**rows[2], "source_len": 10}]


@pytest.mark.parametrize("ncpu", [1, 2])
def test_update_jsonl_reports_unreadable_audio(ncpu, tmp_path, monkeypatch):
    module = _load_scp_module("update_jsonl")
    monkeypatch.setattr(module, "tqdm", lambda items: items)

    def load(path, sr):
        raise RuntimeError("unreadable audio")

    monkeypatch.setattr(module.librosa, "load", load)
    wav = tmp_path / "a.wav"
    wav.touch()
    manifest = tmp_path / "train.jsonl"
    content = json.dumps({"key": "a", "source": str(wav), "source_len": 1}) + "\n"
    manifest.write_text(content, encoding="utf-8")

    with pytest.raises(RuntimeError, match="unreadable audio"):
        module.gen_scp_from_jsonl(str(manifest), str(manifest), ncpu)

    assert manifest.read_text(encoding="utf-8") == content
