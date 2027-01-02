import importlib.util
import os
import sys
import types
import wave
from pathlib import Path

import pytest


def load_generate_subtitle_module():
    script_path = Path(__file__).resolve().parents[1] / "examples" / "subtitle" / "generate_subtitle.py"
    spec = importlib.util.spec_from_file_location("generate_subtitle", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("hard_link", [False, True])
def test_generate_subtitle_rejects_output_pointing_to_input(monkeypatch, tmp_path, capsys, hard_link):
    module = load_generate_subtitle_module()
    source = tmp_path / "recording.wav"
    source.write_bytes(b"original media")
    output = source
    if hard_link:
        output = tmp_path / "recording.srt"
        try:
            os.link(source, output)
        except OSError as exc:
            pytest.skip(f"Cannot create hard link: {exc}")

    def unexpected_model(**kwargs):
        pytest.fail("Input and output should be checked before loading the model")

    monkeypatch.setitem(sys.modules, "funasr", types.SimpleNamespace(AutoModel=unexpected_model))
    monkeypatch.setattr(sys, "argv", ["generate_subtitle.py", str(source), "-o", str(output)])
    with pytest.raises(SystemExit) as stopped:
        module.main()
    assert stopped.value.code == 2
    assert "output must be different from the input" in capsys.readouterr().err
    assert source.read_bytes() == b"original media"


def test_korean_vtt_uses_vad_and_preserves_speakers(monkeypatch, tmp_path):
    module = load_generate_subtitle_module()
    path = tmp_path / "recording.wav"
    path.touch()

    class KoreanModel:
        def __init__(self, **kwargs):
            assert "punc_model" not in kwargs
            assert kwargs["spk_model"] == "cam++"

        def generate(self, **kwargs):
            assert kwargs["language"] == "ko"
            assert kwargs["sentence_timestamp"] == "vad"
            assert kwargs["output_timestamp"] is True
            return [{"sentence_info": [
                {"text": "네", "start": 100, "end": 300, "spk": 1},
                {"text": "맞습니다", "start": 360, "end": 810, "spk": 2},
            ]}]

    monkeypatch.setitem(sys.modules, "funasr", types.SimpleNamespace(AutoModel=KoreanModel))
    monkeypatch.setattr(sys, "argv", ["generate_subtitle.py", str(path), "--format", "vtt",
                                      "--lang", "ko", "--spk", "--device", "cpu"])
    module.main()
    assert path.with_suffix(".vtt").read_text(encoding="utf-8") == (
        "WEBVTT\n\n00:00:00.100 --> 00:00:00.300\n[Speaker 1] 네\n\n"
        "00:00:00.360 --> 00:00:00.810\n[Speaker 2] 맞습니다\n\n"
    )


def test_korean_vtt_explains_how_to_upgrade_before_loading_models(monkeypatch, tmp_path, capsys):
    module = load_generate_subtitle_module()
    path = tmp_path / "recording.wav"
    path.touch()
    monkeypatch.delattr(sys.modules["funasr.cli"], "_korean_subtitle_segments")
    monkeypatch.setattr(sys, "argv", ["generate_subtitle.py", str(path), "--lang", "ko"])
    with pytest.raises(SystemExit) as stopped:
        module.main()
    assert stopped.value.code == 2
    assert "python -m pip install -e ." in capsys.readouterr().err


def test_generate_subtitle_requests_sentence_timestamps_and_writes_segmented_srt(
    monkeypatch, tmp_path
):
    module = load_generate_subtitle_module()
    captured = {}

    def fake_merge_subtitle_segments(segments):
        captured["merge_segments"] = segments
        return segments

    monkeypatch.setattr(module, "merge_subtitle_segments", fake_merge_subtitle_segments)

    class FakeAutoModel:
        def __init__(self, **kwargs):
            captured["model_kwargs"] = kwargs

        def generate(self, **kwargs):
            captured["generate_kwargs"] = kwargs
            if kwargs.get("sentence_timestamp") and kwargs.get("output_timestamp"):
                return [
                    {
                        "text": "<|zh|>First segment Second segment",
                        "sentence_info": [
                            {"start": 0, "end": 3500, "text": "<|zh|>First segment"},
                            {"start": 3500, "end": 7200, "sentence": "Second segment", "spk": 1},
                        ],
                    }
                ]
            return [{"text": "<|zh|>First segment Second segment"}]

    fake_funasr = types.ModuleType("funasr")
    fake_funasr.AutoModel = FakeAutoModel
    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)

    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"fake media")
    output_path = tmp_path / "sub.srt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_subtitle.py",
            str(input_path),
            "-o",
            str(output_path),
            "--lang",
            "zh",
            "--device",
            "cpu",
            "--spk",
        ],
    )

    module.main()

    assert captured["model_kwargs"]["punc_model"] == "ct-punc"
    assert captured["model_kwargs"]["vad_kwargs"] == {"max_single_segment_time": 60000}
    assert captured["generate_kwargs"]["language"] == "zh"
    assert captured["generate_kwargs"]["sentence_timestamp"] is True
    assert captured["generate_kwargs"]["output_timestamp"] is True
    assert captured["generate_kwargs"]["return_time_stamps"] is True
    assert len(captured["merge_segments"]) == 2
    assert output_path.read_text(encoding="utf-8") == (
        "1\n"
        "00:00:00,000 --> 00:00:03,500\n"
        "First segment\n\n"
        "2\n"
        "00:00:03,500 --> 00:00:07,200\n"
        "[Speaker 1] Second segment\n\n"
    )


def test_generate_subtitle_falls_back_to_timestamp_bounds_when_sentence_info_missing(
    monkeypatch, tmp_path
):
    module = load_generate_subtitle_module()

    class FakeAutoModel:
        def __init__(self, **kwargs):
            pass

        def generate(self, **kwargs):
            return [
                {
                    "text": "<|zh|>Full text",
                    "timestamp": [[250, 1000], [1000, 3200]],
                }
            ]

    fake_funasr = types.ModuleType("funasr")
    fake_funasr.AutoModel = FakeAutoModel
    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)

    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"fake media")
    output_path = tmp_path / "sub.srt"
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate_subtitle.py", str(input_path), "-o", str(output_path), "--device", "cpu"],
    )

    module.main()

    assert output_path.read_text(encoding="utf-8") == (
        "1\n"
        "00:00:00,250 --> 00:00:03,200\n"
        "Full text\n\n"
    )


@pytest.mark.parametrize("name", ["Fun-ASR-Nano-2512", "Fun-ASR-MLT-Nano-2512"])
@pytest.mark.parametrize("fmt,mode", [("srt", "readable"), ("vtt", "sentence")])
@pytest.mark.parametrize("spk", [False, True])
def test_nano_keeps_cues_on_each_side_of_a_pause(monkeypatch, tmp_path, name, fmt, mode, spk):
    module = load_generate_subtitle_module()
    path = tmp_path / "recording.wav"
    path.touch()
    config = {}

    class NanoModel:
        def __init__(self, **kwargs):
            config.update(kwargs)

        def generate(self, **kwargs):
            segments = [
                {"text": "你好。", "start": 250, "end": 1250},
                {"text": "再见。", "start": 4250, "end": 5000},
            ]
            result = {"text": "你好。再见。"}
            if name == "Fun-ASR-Nano-2512":
                # Token timestamps alone do not give us separate cues.
                result["timestamps"] = [
                    {"start_time": 0.25, "end_time": 1.25},
                    {"start_time": 4.25, "end_time": 5.0},
                ]
            if spk:
                assert kwargs["sentence_timestamp"] is True
                result["sentence_info"] = [dict(seg, spk=i) for i, seg in enumerate(segments)]
            elif kwargs["sentence_timestamp"] == "vad" or "timestamps" not in result:
                result["sentence_info"] = segments
            return [result]

    monkeypatch.setitem(sys.modules, "funasr", types.SimpleNamespace(AutoModel=NanoModel))
    monkeypatch.setattr(sys, "argv", [
        "generate_subtitle.py", str(path), "--model", f"FunAudioLLM/{name}",
        "--device", "cpu", "--format", fmt, "--segment-mode", mode,
    ] + (["--spk"] if spk else []))
    module.main()
    output = path.with_suffix("." + fmt).read_text(encoding="utf-8")
    sep = "," if fmt == "srt" else "."
    first = "[Speaker 0] 你好。" if spk else "你好。"
    second = "[Speaker 1] 再见。" if spk else "再见。"
    assert f"00:00:00{sep}250 --> 00:00:01{sep}250\n{first}" in output
    assert f"00:00:04{sep}250 --> 00:00:05{sep}000\n{second}" in output
    assert config.get("punc_model") == ("ct-punc" if spk else None)
    assert config.get("spk_model") == ("cam++" if spk else None)
    assert config.get("hub", "ms") == ("hf" if name == "Fun-ASR-Nano-2512" else "ms")
    assert not config.get("trust_remote_code")


@pytest.mark.parametrize("model_name", ["iic/SenseVoiceSmall", "paraformer-zh"])
@pytest.mark.parametrize("labels", [False, True])
@pytest.mark.parametrize("mode", ["sentence", "readable"])
def test_generate_vtt_keeps_transcript_as_plain_text(monkeypatch, tmp_path, model_name, labels, mode):
    module = load_generate_subtitle_module()
    # The actual generated timed cue can include literal markup-like text
    # and newlines (for example a technical talk or a dictated code sample).
    # WebVTT must escape that text, rather than interpreting it as cue markup.
    result = {"sentence_info": [
        {
            "start": 250, "end": 1750,
            "text": 'A < B & C <b>label</b>\r\n\r\n"X" --> Y',
            "spk": 0,
        },
        {"start": 2200, "end": 3250, "text": "Ordinary text.", "spk": 1},
    ]}

    class FakeAutoModel:
        def __init__(self, **kwargs):
            assert kwargs["model"] == model_name
            assert kwargs["device"] == "cpu"

        def generate(self, **kwargs):
            assert kwargs["sentence_timestamp"] is True
            return [result]

    # Use a real tiny PCM WAV as input; only model output is synthetic.
    source = tmp_path / "speech.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * (4 * 16000))
    original = source.read_bytes()
    monkeypatch.setitem(sys.modules, "funasr", types.SimpleNamespace(AutoModel=FakeAutoModel))
    monkeypatch.setattr(sys, "argv", [
        "generate_subtitle.py", str(source), "--model", model_name,
        "--device", "cpu", "--format", "vtt", "--segment-mode", mode,
    ] + (["--spk"] if labels else []))
    module.main()

    first = "[Speaker 0] " if labels else ""
    second = "[Speaker 1] " if labels else ""
    assert source.read_bytes() == original
    assert source.with_suffix(".vtt").read_text(encoding="utf-8") == (
        "WEBVTT\n\n"
        f"00:00:00.250 --> 00:00:01.750\n{first}"
        'A &lt; B &amp; C &lt;b&gt;label&lt;/b&gt;\n"X" --&gt; Y\n\n'
        f"00:00:02.200 --> 00:00:03.250\n{second}Ordinary text.\n\n"
    )
