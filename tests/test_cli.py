import io
import json
import os
import runpy
import subprocess
import sys
import types
from contextlib import redirect_stdout
from unittest.mock import patch

import pytest

from funasr import cli


def test_cli_help_from_source_without_installed_packages():
    result = subprocess.run(
        [sys.executable, "-I", "-S", cli.__file__, "--help"],
        check=True, capture_output=True, text=True,
    )
    assert "--subtitle-segment-mode" in result.stdout
    assert "vtt" in result.stdout


@pytest.mark.parametrize("failure", [FileNotFoundError(), subprocess.CalledProcessError(1, "ffmpeg")])
def test_audio_backend_notices_stay_off_stdout(monkeypatch, capsys, failure):
    from funasr.utils import load_utils

    # Run the same module-level probes that execute before cli.main().
    monkeypatch.setitem(sys.modules, "funasr.download.file", None)
    with patch("subprocess.check_output", side_effect=failure):
        module = runpy.run_path(load_utils.__file__)
    assert module["use_ffmpeg"] is False
    out, err = capsys.readouterr()
    assert out == ""
    assert "ffmpeg" in err.lower()
    assert "url" in err.lower()


def test_import_debug_diagnostics_stay_off_stdout(monkeypatch, capsys):
    import funasr

    monkeypatch.setattr(funasr, "_IMPORT_DEBUG", True)
    monkeypatch.setattr(funasr, "_STRICT_IMPORT", False)
    monkeypatch.setattr(funasr, "_IMPORT_ERRORS", {})
    monkeypatch.setattr(funasr, "_IMPORT_ERROR_TRACEBACKS", {})
    assert funasr.import_submodules("missing_funasr_test_package") == {}
    out, err = capsys.readouterr()
    assert out == ""
    assert "missing_funasr_test_package" in err


class DummyAutoModel:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.instances.append(self)

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return [{"text": "hello"}]


class SubtitleAutoModel(DummyAutoModel):
    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        if kwargs.get("sentence_timestamp") and kwargs.get("output_timestamp"):
            return [
                {
                    "text": "<|zh|>第一句。第二句。",
                    "sentence_info": [
                        {"start": 0, "end": 1200, "text": "<|zh|>第一句。"},
                        {"start": 1200, "end": 2600, "sentence": "第二句。"},
                    ],
                }
            ]
        return [{"text": "<|zh|>第一句。第二句。"}]


class ContinuationSubtitleAutoModel(DummyAutoModel):
    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return [
            {
                "text": "甲，乙。",
                "sentence_info": [
                    {"start": 0, "end": 500, "text": "甲，"},
                    {"start": 600, "end": 1200, "text": "乙。"},
                ],
            }
        ]


@pytest.mark.parametrize("input_kind", ["missing", "directory", "later_missing"])
def test_cli_rejects_invalid_audio_paths_before_loading_model(tmp_path, capsys, input_kind):
    valid_path = tmp_path / "first.wav"
    valid_path.write_bytes(b"not a real wav")
    invalid_path = tmp_path / "missing.wav"
    if input_kind == "directory":
        invalid_path.mkdir()
    paths = [str(invalid_path)]
    if input_kind == "later_missing":
        paths.insert(0, str(valid_path))
    out_dir = tmp_path / "output"
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )

    with (
        patch.object(sys, "argv", ["funasr", *paths, "-o", str(out_dir)]),
        patch.dict(sys.modules, {"torch": fake_torch}),
        patch("funasr.AutoModel", side_effect=AssertionError("model was loaded")) as model,
        pytest.raises(SystemExit) as exc_info,
    ):
        cli.main()

    assert exc_info.value.code == 1
    assert capsys.readouterr().err == f"Error: file not found: {invalid_path}\n"
    model.assert_not_called()
    assert not out_dir.exists()


@pytest.mark.parametrize("fmt", ["json", "text", "srt", "vtt", "tsv"])
@pytest.mark.parametrize("verbose", [False, True])
def test_cli_reserves_stdout_for_results(tmp_path, monkeypatch, capsys, fmt, verbose):
    audio = tmp_path / "audio.wav"
    audio.touch()

    class NoisyModel:
        def __init__(self, **kwargs):
            print("funasr version: fixture")

        def generate(self, **kwargs):
            print("inference diagnostic")
            return [{"text": "hello", "timestamp": [[0, 1200]]}]

    class Package:
        @property
        def __version__(self):
            print("version lookup")
            return "fixture"

        @property
        def AutoModel(self):
            print("model import")
            return NoisyModel

    monkeypatch.setitem(sys.modules, "funasr", Package())
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    argv = ["funasr", str(audio), "--device", "cpu", "--timestamps", "-f", fmt]
    monkeypatch.setattr(sys, "argv", argv + (["--verbose"] if verbose else []))
    cli.main()
    out, err = capsys.readouterr()
    if fmt == "json":
        assert json.loads(out)["timestamps"] == [[0, 1200]]
    else:
        assert out == {
            "text": "hello\n",
            "srt": "1\n00:00:00,000 --> 00:00:01,200\nhello\n\n",
            "vtt": "WEBVTT\n\n00:00:00.000 --> 00:00:01.200\nhello\n\n",
            "tsv": "start\tend\ttext\n0.000\t0.000\thello\n",
        }[fmt]
    for message in ("version lookup", "model import", "funasr version: fixture", "inference diagnostic"):
        assert message in err
    assert ("Done in" in err) == verbose


def test_cli_restores_stdout_when_inference_fails(tmp_path, monkeypatch, capsys):
    audio = tmp_path / "audio.wav"
    audio.touch()

    class BrokenModel(DummyAutoModel):
        def generate(self, **kwargs):
            print("inference diagnostic")
            raise RuntimeError("failure")

    monkeypatch.setitem(sys.modules, "funasr", types.SimpleNamespace(AutoModel=BrokenModel))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    monkeypatch.setattr(sys, "argv", ["funasr", str(audio), "--device", "cpu", "-f", "json"])
    with pytest.raises(RuntimeError, match="failure"):
        cli.main()
    print("restored")
    out, err = capsys.readouterr()
    assert out == "restored\n"
    assert "inference diagnostic" in err


def test_cli_passes_hub_to_auto_model(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"not a real wav")
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )

    DummyAutoModel.instances = []
    argv = ["funasr", "--hub", "hf", str(audio_path)]

    with (
        patch.object(sys, "argv", argv),
        patch.dict(sys.modules, {"torch": fake_torch}),
        patch("funasr.AutoModel", DummyAutoModel),
        redirect_stdout(io.StringIO()) as stdout,
    ):
        cli.main()

    assert DummyAutoModel.instances[0].kwargs["hub"] == "hf"
    assert stdout.getvalue().strip() == "hello"


def test_cli_routes_multiple_hotwords_to_paraformer_hotword(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"not a real wav")
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )

    DummyAutoModel.instances = []
    argv = [
        "funasr",
        "--model",
        "paraformer",
        "--hotwords",
        "FunASR, ModelScope",
        str(audio_path),
    ]

    with (
        patch.object(sys, "argv", argv),
        patch.dict(sys.modules, {"torch": fake_torch}),
        patch("funasr.AutoModel", DummyAutoModel),
        redirect_stdout(io.StringIO()),
    ):
        cli.main()

    generate_kwargs = DummyAutoModel.instances[0].generate_kwargs
    assert generate_kwargs["hotword"] == "FunASR ModelScope"
    assert "hotwords" not in generate_kwargs


def test_timestamp_bounds_skip_malformed_entries():
    assert cli._timestamp_bounds_ms(
        {
            "timestamp": [
                [None, 1000],
                ["bad", "2000"],
                [0, float("inf")],
                {"start_time": "-inf", "end_time": 1.0},
                ["1200.0", "2600.0"],
                {"start": "0.5", "end": "1.0"},
                {"start_time": "oops", "end_time": "2.0"},
            ]
        }
    ) == (500, 2600)


def test_multiple_outputs_share_inference_but_keep_format_specific_boundaries(tmp_path, monkeypatch):
    audio = tmp_path / "clip.wav"
    audio.touch()
    calls = []

    class Model(ContinuationSubtitleAutoModel):
        def generate(self, **kwargs):
            calls.append(kwargs)
            return super().generate(**kwargs)

    monkeypatch.setattr(sys, "argv", [
        "funasr", str(audio), "-f", "json", "-o", str(tmp_path),
        "--also-save", "srt", "--also-save", "vtt", "--also-save", "json",
    ])
    with patch("funasr.AutoModel", Model):
        cli.main()

    assert len(calls) == 1
    assert calls[0]["sentence_timestamp"] is True
    data = json.loads(audio.with_suffix(".json").read_text(encoding="utf-8"))
    assert [s["text"] for s in data["segments"]] == ["甲，", "乙。"]
    assert "timestamps" not in data
    assert audio.with_suffix(".srt").read_text(encoding="utf-8").strip().splitlines() == [
        "1", "00:00:00,000 --> 00:00:01,200", "甲，乙。",
    ]
    assert audio.with_suffix(".vtt").read_text(encoding="utf-8").strip().splitlines() == [
        "WEBVTT", "", "00:00:00.000 --> 00:00:01.200", "甲，乙。",
    ]


def test_extra_outputs_are_checked_before_model_loading(tmp_path, monkeypatch, capsys):
    audio = tmp_path / "clip.json"
    audio.write_bytes(b"existing")
    argv = ["funasr", str(audio), "--also-save", "json"]
    for options, error in [([], "--output-dir"), (["-o", str(tmp_path)], "would overwrite input")]:
        monkeypatch.setattr(sys, "argv", argv + options)
        with patch("funasr.AutoModel") as model, pytest.raises(SystemExit):
            cli.main()
        model.assert_not_called()
        assert error in capsys.readouterr().err
    assert audio.read_bytes() == b"existing"
    assert not audio.with_suffix(".txt").exists()


@pytest.mark.parametrize("collision", ["directory", "link", "dangling"])
def test_extra_output_collision_keeps_existing_primary(tmp_path, monkeypatch, capsys, collision):
    audio = tmp_path / "clip.wav"
    audio.touch()
    primary = tmp_path / "clip.txt"
    primary.write_bytes(b"previous")
    extra = tmp_path / "clip.srt"
    if collision == "directory":
        extra.mkdir()
    elif collision == "dangling":
        try:
            extra.symlink_to(tmp_path / "missing" / "clip.srt")
        except OSError as exc:
            pytest.skip(f"Cannot create a symlink: {exc}")
    else:
        os.link(primary, extra)
    monkeypatch.setattr(sys, "argv", ["funasr", str(audio), "--also-save", "srt", "-o", str(tmp_path)])
    with patch("funasr.AutoModel") as model, pytest.raises(SystemExit):
        cli.main()
    model.assert_not_called()
    assert "clip.srt" in capsys.readouterr().err
    assert primary.read_bytes() == b"previous"


@pytest.mark.parametrize("change", ["link", "replace", "create", "edit"])
def test_changed_output_keeps_inputs_and_previous_result(tmp_path, monkeypatch, change):
    audio = tmp_path / "clip.wav"
    later = tmp_path / "later.wav"
    primary = tmp_path / "clip.txt"
    extra = tmp_path / "clip.json"
    audio.touch()
    later.write_bytes(b"recording")
    primary.write_bytes(b"previous")
    if change in ("edit", "replace"):
        extra.write_bytes(b"old")

    def transcribe(**kwargs):
        if kwargs["input"] == str(audio):
            if change == "replace":
                extra.unlink()
            if change in ("link", "replace"):
                os.link(later, extra)
            else:
                extra.write_bytes(b"edited during transcription")
        return [{"text": "result"}]

    monkeypatch.setattr(sys, "argv", [
        "funasr", str(audio), str(later), "--also-save", "json", "-o", str(tmp_path),
    ])
    with patch("funasr.AutoModel") as model, pytest.raises(SystemExit, match="clip.json"):
        model.return_value.generate.side_effect = transcribe
        cli.main()
    assert later.read_bytes() == b"recording"
    assert primary.read_bytes() == b"previous"
    if change in ("create", "edit"):
        assert extra.read_bytes() == b"edited during transcription"


def test_extra_outputs_do_not_repeat_channel_inference(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    audio = tmp_path / "stereo.wav"
    sf.write(audio, np.full((8000, 2), 0.2), 8000)
    monkeypatch.setattr(sys, "argv", [
        "funasr", str(audio), "--split-channels", "-o", str(tmp_path),
        "-f", "srt", "--also-save", "tsv", "--also-save", "json",
    ])
    with patch("funasr.AutoModel") as model:
        model.return_value.generate.side_effect = [
            [{"text": side, "sentence_info": [{"text": side, "start": start, "end": 920}]}]
            for side, start in [("Left", 300), ("Right", 10)]
        ]
        cli.main()
    assert model.return_value.generate.call_count == 2
    data = json.loads(audio.with_suffix(".json").read_text(encoding="utf-8"))
    assert [seg["channel"] for seg in data["segments"]] == ["R", "L"]
    for suffix in (".tsv", ".srt"):
        output = audio.with_suffix(suffix).read_text(encoding="utf-8")
        assert output.index("Right") < output.index("Left")


def test_cli_srt_requests_sentence_timestamps_and_writes_segmented_output(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"not a real wav")
    out_dir = tmp_path / "subs"
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )

    SubtitleAutoModel.instances = []
    argv = [
        "funasr",
        str(audio_path),
        "--output-format",
        "srt",
        "--output-dir",
        str(out_dir),
        "--lang",
        "zh",
    ]

    with (
        patch.object(sys, "argv", argv),
        patch.dict(sys.modules, {"torch": fake_torch}),
        patch("funasr.AutoModel", SubtitleAutoModel),
        redirect_stdout(io.StringIO()),
    ):
        cli.main()

    instance = SubtitleAutoModel.instances[0]
    assert instance.kwargs["punc_model"] == "ct-punc"
    assert instance.generate_kwargs["language"] == "zh"
    assert instance.generate_kwargs["sentence_timestamp"] is True
    assert instance.generate_kwargs["output_timestamp"] is True
    assert instance.generate_kwargs["return_time_stamps"] is True
    assert (out_dir / "sample.srt").read_text(encoding="utf-8") == (
        "1\n"
        "00:00:00,000 --> 00:00:01,200\n"
        "第一句。\n\n"
        "2\n"
        "00:00:01,200 --> 00:00:02,600\n"
        "第二句。\n"
    )


@pytest.mark.parametrize("fmt", ["srt", "vtt", "tsv"])
def test_nano_subtitles_use_separate_vad_cues_with_token_timestamps(tmp_path, monkeypatch, fmt):
    audio = tmp_path / "my clip.wav"
    audio.touch()

    class NanoModel:
        def __init__(self, **kwargs):
            assert kwargs["vad_model"] == "fsmn-vad"
            assert "punc_model" not in kwargs

        def generate(self, **kwargs):
            assert kwargs["language"] == "en"
            assert kwargs["output_timestamp"] and kwargs["return_time_stamps"]
            # Nano supplies its own punctuation. Without explicit VAD sentences,
            # the pipeline returns token times but no sentence boundaries.
            segments = [
                {"text": "Hello!", "start": 120, "end": 840, "timestamp": [[120, 840]]},
                {"text": "Welcome.", "start": 5160, "end": 5820, "timestamp": [[5160, 5820]]},
            ]
            return [{
                "text": "Hello! Welcome.",
                "timestamps": [
                    {"token": "Hello!", "start_time": 0.12, "end_time": 0.84},
                    {"token": "Welcome.", "start_time": 5.16, "end_time": 5.82},
                ],
                "sentence_info": segments if kwargs.get("sentence_timestamp") == "vad" else [],
            }]

    argv = ["funasr", str(audio), "-m", "fun-asr-nano", "-l", "en", "-f", fmt, "-o", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with patch("funasr.AutoModel", NanoModel):
        cli.main()

    rows = audio.with_suffix("." + fmt).read_text(encoding="utf-8").splitlines()
    if fmt == "tsv":
        assert rows == ["start\tend\ttext", "0.120\t0.840\tHello!", "5.160\t5.820\tWelcome."]
    elif fmt == "vtt":
        assert rows == [
            "WEBVTT", "", "00:00:00.120 --> 00:00:00.840", "Hello!", "",
            "00:00:05.160 --> 00:00:05.820", "Welcome.",
        ]
    else:
        assert rows == [
            "1", "00:00:00,120 --> 00:00:00,840", "Hello!", "",
            "2", "00:00:05,160 --> 00:00:05,820", "Welcome.",
        ]


@pytest.mark.parametrize("mode, count", [("readable", 3), ("sentence", 1)])
def test_nano_subtitle_pauses_within_one_vad_segment(tmp_path, monkeypatch, mode, count):
    class PausedNano(DummyAutoModel):
        def generate(self, **kwargs):
            tokens = ["一", "，", "二", "，", "三", "。"]
            times = [[100, 250], [250, 250], [1250, 1500], [1500, 1500], [3100, 3400], [3400, 3500]]
            return [
                {
                    "text": "".join(tokens),
                    "timestamps": [
                        {"token": t, "start_time": a / 1000, "end_time": b / 1000}
                        for t, (a, b) in zip(tokens, times)
                    ],
                    "sentence_info": [
                        {"text": "".join(tokens), "start": 100, "end": 3500, "timestamp": times}
                    ],
                }
            ]

    audio = tmp_path / "speech.wav"
    audio.touch()
    argv = ["funasr", str(audio), "-m", "fun-asr-nano", "-f", "srt", "-o", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["--subtitle-segment-mode", mode])
    with patch("funasr.AutoModel", PausedNano):
        cli.main()
    srt = (tmp_path / "speech.srt").read_text(encoding="utf-8")
    assert srt.count("-->") == count
    if mode == "readable":
        assert "00:00:00,100 --> 00:00:00,250\n一，" in srt
        assert "00:00:01,250 --> 00:00:01,500\n二，" in srt
        assert "00:00:03,100 --> 00:00:03,500\n三。" in srt
    else:
        assert "00:00:00,100 --> 00:00:03,500\n一，二，三。" in srt


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("Hello,", " world", ["Hello,", "world"]),
        ("你", "好", ["你", "好"]),
        ("Fun", "ASR", ["FunASR"]),
        ("오", "늘입니다", ["오늘입니다"]),
        ("3.", "14", ["3.14"]),
        ("yes", "!", ["yes!"]),
        ("，", "好", ["，好"]),
    ],
)
def test_nano_pauses_respect_text_boundaries(left, right, expected):
    segment = {"text": left + right, "start": 0, "end": 1500, "timestamp": [[0, 250], [1250, 1500]]}
    tokens = [
        {"token": left, "start_time": 0, "end_time": 0.25},
        {"token": right, "start_time": 1.25, "end_time": 1.5},
    ]
    original = json.dumps([segment, tokens])
    assert [s["text"] for s in cli._nano_subtitle_segments([segment], tokens)] == expected
    assert json.dumps([segment, tokens]) == original


def test_nano_pauses_require_exact_alignment_within_each_vad_segment():
    first = {"text": "ONE", "start": 0, "end": 500, "timestamp": [[0, 500]]}
    second = {"text": "二三", "start": 1000, "end": 2750, "timestamp": [[1000, 1250], [2500, 2750]]}
    segments = [first, second]
    tokens = [
        {"token": "one", "start_time": 0, "end_time": 0.5},
        {"token": "二", "start_time": 1, "end_time": 1.25},
        {"token": "三", "start_time": 2.5, "end_time": 2.75},
    ]
    cues = cli._nano_subtitle_segments(segments, tokens)
    assert [(s["text"], s["start"], s["end"]) for s in cues] == [
        ("ONE", 0, 500),
        ("二", 1000, 1250),
        ("三", 2500, 2750),
    ]
    for bad in (None, tokens[:-1], tokens + [tokens[0]], tokens[:2] + [None]):
        assert cli._nano_subtitle_segments(segments, bad) == segments
    for patch in ({"token": "四"}, {"start_time": 2.6}, {"end_time": float("nan")}):
        bad = tokens[:2] + [dict(tokens[-1], **patch)]
        assert cli._nano_subtitle_segments(segments, bad) == segments
    second["timestamp"][1][0] = 1100
    tokens[2]["start_time"] = 1.1
    assert cli._nano_subtitle_segments(segments, tokens) == segments


def test_nano_speaker_subtitles_keep_full_speaker_turns(tmp_path, monkeypatch):
    audio = tmp_path / "turns.wav"
    audio.touch()
    argv = ["funasr", str(audio), "-m", "fun-asr-nano", "--spk", "-f", "srt"]
    monkeypatch.setattr(sys, "argv", argv)
    with patch("funasr.AutoModel", SubtitleAutoModel):
        cli.main()
    model = SubtitleAutoModel.instances[-1]
    assert model.kwargs["spk_model"] == "cam++"
    assert "punc_model" not in model.kwargs
    assert model.generate_kwargs["sentence_timestamp"] is True


@pytest.mark.parametrize("fmt, expected", [("srt", ""), ("tsv", "start\tend\ttext")])
@pytest.mark.parametrize("model_name", list(cli.MODEL_CONFIGS))
def test_silence_does_not_emit_an_empty_cue(fmt, expected, model_name):
    # Dad asked who wanted smooth jazz. This is the reply.
    reply = "anyone-for-smooth-jazz.wav"
    assert cli._format_output("", [], [], fmt, reply, model_name, None, 0) == expected


@pytest.mark.parametrize("fmt", ["srt", "vtt", "tsv"])
@pytest.mark.parametrize("spk", [False, True])
def test_sensevoice_korean_subtitles_preserve_vad_boundaries(tmp_path, monkeypatch, fmt, spk):
    audio = tmp_path / "ko.wav"
    audio.touch()

    class KoreanModel:
        def __init__(self, **kwargs):
            assert "punc_model" not in kwargs
            assert kwargs.get("spk_model") == ("cam++" if spk else None)

        def generate(self, **kwargs):
            assert kwargs["sentence_timestamp"] == "vad"
            assert kwargs["output_timestamp"] and kwargs["return_time_stamps"]
            assert kwargs["language"] == "ko"
            return [{"text": "네 맞습니다", "sentence_info": [
                {"text": "<|ko|>네", "start": 120, "end": 530, "spk": 0},
                {"text": "맞습니다", "start": 610, "end": 1700, "spk": 0},
            ]}]

    argv = ["funasr", str(audio), "--language", "ko", "-f", fmt, "-o", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + (["--spk"] if spk else []))
    with patch("funasr.AutoModel", KoreanModel):
        cli.main()

    rows = audio.with_suffix("." + fmt).read_text(encoding="utf-8").splitlines()
    if fmt == "tsv":
        assert rows[1:] == ["0.120\t0.530\t네", "0.610\t1.700\t맞습니다"]
    elif fmt == "vtt":
        assert rows == [
            "WEBVTT", "", "00:00:00.120 --> 00:00:00.530", "네", "",
            "00:00:00.610 --> 00:00:01.700", "맞습니다",
        ]
    else:
        assert rows[1:3] == ["00:00:00,120 --> 00:00:00,530", "네"]
        assert rows[5:7] == ["00:00:00,610 --> 00:00:01,700", "맞습니다"]


@pytest.mark.parametrize("language", [None, "auto", "zh", "en", "yue", "ja"])
def test_sensevoice_other_subtitles_keep_punctuation(tmp_path, monkeypatch, language):
    audio = tmp_path / "in.wav"
    audio.touch()
    argv = ["funasr", str(audio), "-f", "tsv"]
    monkeypatch.setattr(sys, "argv", argv + (["-l", language] if language else []))
    with patch("funasr.AutoModel", SubtitleAutoModel):
        cli.main()
    model = SubtitleAutoModel.instances[-1]
    assert model.kwargs["punc_model"] == "ct-punc"
    assert model.generate_kwargs["sentence_timestamp"] is True


@pytest.mark.parametrize("model, fmt", [("sensevoice", "text"), ("sensevoice", "json"),
                                         ("paraformer", "srt")])
def test_korean_hint_alone_does_not_change_other_routes(tmp_path, monkeypatch, model, fmt):
    audio = tmp_path / "in.wav"
    audio.touch()
    monkeypatch.setattr(sys, "argv", ["funasr", str(audio), "-m", model, "-l", "ko", "-f", fmt])
    with patch("funasr.AutoModel", SubtitleAutoModel):
        cli.main()
    instance = SubtitleAutoModel.instances[-1]
    if model == "sensevoice":
        assert "punc_model" not in instance.kwargs
        assert "sentence_timestamp" not in instance.generate_kwargs
    else:
        assert instance.kwargs["punc_model"] == "ct-punc"
        assert instance.generate_kwargs["sentence_timestamp"] is True


def test_korean_cues_split_only_between_space_delimited_words():
    text = "하위 문화를 명확하게 구분하는"
    pieces = list(text.replace(" ", ""))
    times = [[i * 800, (i + 1) * 800] for i in range(len(pieces))]
    segment = {"text": text, "start": 0, "end": times[-1][1], "spk": 3,
               "words": pieces, "timestamp": times}
    cues = cli._korean_subtitle_segments([segment])
    assert len(cues) == 2
    assert " ".join(c["text"] for c in cues) == text
    assert all(c["end"] - c["start"] <= 8000 and c["spk"] == 3 for c in cues)
    assert cues[0]["end"] == cues[1]["start"]
    assert cues[0]["end"] in (4000, 7200)
    for invalid in ({"words": []}, {"words": ["다른"] * len(pieces)}, {"timestamp": None}):
        bad = dict(segment, **invalid)
        assert cli._korean_subtitle_segments([bad]) == [bad]


def test_cli_srt_supports_readable_and_sentence_segment_modes(tmp_path):
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"not a real wav")
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False)
    )

    outputs = {}
    for mode in ("readable", "sentence"):
        out_dir = tmp_path / mode
        argv = [
            "funasr",
            str(audio_path),
            "--output-format",
            "srt",
            "--output-dir",
            str(out_dir),
        ]
        if mode == "sentence":
            argv.extend(["--subtitle-segment-mode", "sentence"])

        with (
            patch.object(sys, "argv", argv),
            patch.dict(sys.modules, {"torch": fake_torch}),
            patch("funasr.AutoModel", ContinuationSubtitleAutoModel),
            redirect_stdout(io.StringIO()),
        ):
            cli.main()
        outputs[mode] = (out_dir / "sample.srt").read_text(encoding="utf-8")

    assert outputs["readable"] == "1\n00:00:00,000 --> 00:00:01,200\n甲，乙。\n"
    assert outputs["sentence"] == (
        "1\n00:00:00,000 --> 00:00:00,500\n甲，\n\n"
        "2\n00:00:00,600 --> 00:00:01,200\n乙。\n"
    )


def test_vtt_escapes_plain_text_and_keeps_overlapping_cues_in_time_order():
    segments = [
        {"start": 1000, "end": 3601123, "text": "later"},
        {"start": 1, "end": 1200, "text": '<b>A & B</b>\r\n\r\n"X" --> Y'},
        {"start": 1, "end": 100, "text": "same time"},
        {"start": 2, "end": 5, "text": " \n", "speaker": 0},
        {"start": 6, "end": 6, "text": "empty range"},
        {"start": 12, "end": 10, "text": "inverted"},
        {"start": float("nan"), "end": 10, "text": "bad time"},
    ]
    assert cli.format_vtt(segments, labels=True) == (
        "WEBVTT\n\n"
        '00:00:00.001 --> 00:00:01.200\n&lt;b&gt;A &amp; B&lt;/b&gt;\n"X" --&gt; Y\n\n'
        "00:00:00.001 --> 00:00:00.100\nsame time\n\n"
        "00:00:01.000 --> 01:00:01.123\nlater\n"
    )
    assert segments[0]["text"] == "later"


@pytest.mark.parametrize("mode", ["readable", "sentence"])
def test_vtt_matches_srt_grouping(tmp_path, monkeypatch, mode):
    audio = tmp_path / "中文.wav"
    audio.touch()
    monkeypatch.setattr(sys, "argv", [
        "funasr", str(audio), "-f", "vtt", "-o", str(tmp_path), "--subtitle-segment-mode", mode,
    ])
    with patch("funasr.AutoModel", ContinuationSubtitleAutoModel):
        cli.main()
    model = ContinuationSubtitleAutoModel.instances[-1]
    assert model.kwargs["punc_model"] == "ct-punc"
    assert model.generate_kwargs["sentence_timestamp"] is True
    assert model.generate_kwargs["output_timestamp"] and model.generate_kwargs["return_time_stamps"]
    data = audio.with_suffix(".vtt").read_text(encoding="utf-8")
    if mode == "readable":
        assert data == "WEBVTT\n\n00:00:00.000 --> 00:00:01.200\n甲，乙。\n"
    else:
        assert data == (
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.500\n甲，\n\n"
            "00:00:00.600 --> 00:00:01.200\n乙。\n"
        )


@pytest.mark.parametrize("model", ["sensevoice", "fun-asr-nano", "fun-asr-mlt-nano"])
def test_vtt_silence_and_fallback_bounds(tmp_path, model):
    import soundfile as sf

    audio = tmp_path / "demo.wav"
    sf.write(audio, [0.1] * 8000, 16000)

    def render(text, timestamps=None):
        return cli._format_output(text, [], timestamps, "vtt", str(audio), model, None, 0)

    assert render("") == "WEBVTT\n\n"
    assert render("A&B") == "WEBVTT\n\n00:00:00.000 --> 00:00:00.500\nA&amp;B\n"
    assert render("Hello", [[60, 420]]) == "WEBVTT\n\n00:00:00.060 --> 00:00:00.420\nHello\n"


def test_vtt_requires_separate_files_for_multiple_inputs(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["funasr", "a.wav", "b.wav", "-f", "vtt"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--output-dir (-o) for multiple input files" in capsys.readouterr().err


def test_vtt_no_timing_keeps_previous_export(tmp_path, monkeypatch):
    audio = tmp_path / "missing-duration.wav"
    audio.touch()
    output = audio.with_suffix(".vtt")
    output.write_text("previous", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["funasr", str(audio), "-f", "vtt", "-o", str(tmp_path)])
    with patch("funasr.AutoModel", DummyAutoModel), pytest.raises(SystemExit, match="WebVTT"):
        cli.main()
    assert output.read_text(encoding="utf-8") == "previous"


def test_merge_subtitle_segments_groups_continuation_cues():
    segments = [
        {"start": 98520, "end": 99900, "text": "救护车上常用的呼吸机、"},
        {"start": 100140, "end": 100500, "text": "除颤仪，"},
        {"start": 100620, "end": 101580, "text": "属于二类医疗器械。"},
    ]

    assert cli.merge_subtitle_segments(segments) == [
        {
            "start": 98520,
            "end": 101580,
            "text": "救护车上常用的呼吸机、除颤仪，属于二类医疗器械。",
        }
    ]


def test_merge_subtitle_segments_keeps_continuation_chain_with_its_ending():
    segments = [
        {
            "start": 93000,
            "end": 95500,
            "text": "而君逸公司连医疗器械经营资质都不具备，",
        },
        {"start": 95700, "end": 99900, "text": "救护车上常用的呼吸机、"},
        {"start": 100140, "end": 100500, "text": "除颤仪，"},
        {"start": 100620, "end": 101580, "text": "属于二类医疗器械。"},
    ]

    assert cli.merge_subtitle_segments(segments) == [
        {
            "start": 93000,
            "end": 95500,
            "text": "而君逸公司连医疗器械经营资质都不具备，",
        },
        {
            "start": 95700,
            "end": 101580,
            "text": "救护车上常用的呼吸机、除颤仪，属于二类医疗器械。",
        },
    ]


def test_merge_subtitle_segments_repacks_false_sentence_boundary_after_tiny_gap():
    segments = [
        {"start": 148930, "end": 149830, "text": "就在八月二十五日，"},
        {
            "start": 150010,
            "end": 151930,
            "text": "上汽大通直接向平台发起投诉，",
        },
        {
            "start": 152170,
            "end": 153970,
            "text": "投诉对象是那些转述基金会。",
        },
        {"start": 154030, "end": 155050, "text": "声明的自媒体文章，"},
        {
            "start": 155470,
            "end": 157330,
            "text": "上汽大通的投诉内容写的很清楚，",
        },
    ]

    assert cli.merge_subtitle_segments(segments) == [
        {
            "start": 148930,
            "end": 151930,
            "text": "就在八月二十五日，上汽大通直接向平台发起投诉，",
        },
        {
            "start": 152170,
            "end": 157330,
            "text": "投诉对象是那些转述基金会。声明的自媒体文章，上汽大通的投诉内容写的很清楚，",
        },
    ]


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("the chieftain called,", "for the boy.", "the chieftain called, for the boy."),
        ("OK.", "Next one.", "OK. Next one."),
        ("Да,", "конечно.", "Да, конечно."),
        ("Voilà:", "état final.", "Voilà: état final."),
        ("네.", "맞아요.", "네. 맞아요."),
        ("Và", "sau đó.", "Và sau đó."),
        ("版本,", "中文", "版本,中文"),
        ("好，", "OK", "好，OK"),
    ],
)
def test_merge_subtitle_segments_spaces_text_after_ascii_punctuation(
    left, right, expected
):
    segments = [
        {"start": 0, "end": 900, "text": left},
        {"start": 950, "end": 1900, "text": right},
    ]

    assert [cue["text"] for cue in cli.merge_subtitle_segments(segments)] == [expected]


def test_merge_subtitle_segments_groups_two_character_sentence():
    segments = [
        {"start": 12450, "end": 12690, "text": "突然。"},
        {"start": 12750, "end": 15150, "text": "捐十万立刻被全网吹成仗义好人。"},
    ]

    assert cli.merge_subtitle_segments(segments) == [
        {
            "start": 12450,
            "end": 15150,
            "text": "突然。捐十万立刻被全网吹成仗义好人。",
        }
    ]


def test_merge_subtitle_segments_preserves_hard_boundaries():
    segments = [
        {"start": 0, "end": 1200, "text": "第一句。", "speaker": 0},
        {"start": 1200, "end": 2600, "text": "第二句。", "speaker": 0},
        {"start": 2700, "end": 3000, "text": "甲，", "speaker": 0},
        {"start": 3100, "end": 3600, "text": "乙。", "speaker": 1},
        {"start": 5000, "end": 5300, "text": "丙，", "speaker": 1},
        {"start": 6000, "end": 6500, "text": "丁。", "speaker": 1},
    ]

    assert cli.merge_subtitle_segments(segments) == segments


def test_merge_subtitle_segments_splits_overlong_source_with_token_timestamps():
    text = "甲" * 60
    timestamps = [[index * 300, index * 300 + 120] for index in range(len(text))]
    segments = [
        {
            "start": timestamps[0][0],
            "end": timestamps[-1][1],
            "text": text,
            "timestamp": timestamps,
        }
    ]

    cues = cli.merge_subtitle_segments(segments)

    assert len(cues) > 1
    assert "".join(cue["text"] for cue in cues) == text
    assert [timestamp for cue in cues for timestamp in cue["timestamp"]] == timestamps
    assert all(cue["end"] - cue["start"] <= 8000 for cue in cues)
    assert all(len(cue["text"]) <= 42 for cue in cues)


def test_merge_subtitle_segments_keeps_word_timestamp_boundaries():
    timestamps = [[0, 900], [1000, 1900], [2000, 2900]]
    segments = [
        {
            "start": 0,
            "end": 2900,
            "text": "hello, world! again",
            "timestamp": timestamps,
        }
    ]

    assert cli.merge_subtitle_segments(
        segments, max_duration_ms=2000, max_chars=13
    ) == [
        {
            "start": 0,
            "end": 1900,
            "text": "hello, world!",
            "timestamp": timestamps[:2],
        },
        {
            "start": 2000,
            "end": 2900,
            "text": "again",
            "timestamp": timestamps[2:],
        },
    ]


def test_merge_subtitle_segments_preserves_overlong_source_without_timestamps():
    segment = {"start": 0, "end": 12000, "text": "没有时间戳的长句" * 8}

    assert cli.merge_subtitle_segments([segment]) == [segment]


def test_merge_subtitle_segments_preserves_unalignable_token_timestamps():
    segment = {
        "start": 0,
        "end": 12000,
        "text": "어디 통화하고 있는 거네 지금",
        "timestamp": [[index * 1000, index * 1000 + 900] for index in range(8)],
    }

    assert cli.merge_subtitle_segments([segment]) == [segment]


def test_merge_subtitle_segments_keeps_indivisible_overlong_token():
    segment = {
        "start": 0,
        "end": 12000,
        "text": "supercalifragilisticexpialidocious",
        "timestamps": [[0, 12000]],
        "words": ["supercalifragilisticexpialidocious"],
    }

    assert cli.merge_subtitle_segments([segment]) == [segment]


def test_merge_subtitle_segments_preserves_source_around_indivisible_token():
    segment = {
        "start": 0,
        "end": 14000,
        "text": "before supercalifragilisticexpialidocious after",
        "timestamps": [[0, 900], [1000, 13000], [13100, 14000]],
        "words": ["before", "supercalifragilisticexpialidocious", "after"],
    }

    assert cli.merge_subtitle_segments([segment]) == [segment]


def test_merge_subtitle_segments_rejects_partially_invalid_timestamps():
    segment = {
        "start": 0,
        "end": 12000,
        "text": "hello world",
        "timestamp": [[0, 900], [1000], [11100, 12000]],
    }

    assert cli.merge_subtitle_segments([segment]) == [segment]


def test_merge_subtitle_segments_rejects_out_of_order_timestamps():
    segment = {
        "start": 0,
        "end": 12000,
        "text": "hello world again",
        "timestamp": [[0, 1000], [5000, 6000], [2000, 3000]],
    }

    assert cli.merge_subtitle_segments([segment]) == [segment]


def test_merge_subtitle_segments_rejects_negative_timestamps():
    segment = {
        "start": 0,
        "end": 12000,
        "text": "hello world",
        "timestamp": [[-100, 3900], [4000, 7900]],
    }

    assert cli.merge_subtitle_segments([segment]) == [segment]


def test_merge_subtitle_segments_rejects_non_finite_timestamps():
    segment = {
        "start": 0,
        "end": 12000,
        "text": "hello",
        "timestamp": [[0, float("inf")]],
    }

    assert cli.merge_subtitle_segments([segment]) == [segment]


def test_merge_subtitle_segments_does_not_infer_unsupported_script_surfaces():
    segment = {
        "start": 0,
        "end": 12000,
        "text": "مرح",
        "timestamp": [[0, 3900], [4000, 7900], [8000, 12000]],
    }

    assert cli.merge_subtitle_segments([segment]) == [segment]


def test_merge_subtitle_segments_uses_explicit_word_surfaces():
    timestamps = [[index * 1000, index * 1000 + 900] for index in range(8)]
    segment = {
        "start": 0,
        "end": 7900,
        "text": "어디 통화하고 있는 거네 지금",
        "timestamp": timestamps,
        "words": ["어", "디", "통화", "하고", "있는", "거", "네", "지금"],
    }

    assert cli.merge_subtitle_segments(
        [segment], max_duration_ms=3900, max_chars=42
    ) == [
        {
            "start": 0,
            "end": 3900,
            "text": "어디 통화하고",
            "timestamp": timestamps[:4],
        },
        {
            "start": 4000,
            "end": 7900,
            "text": "있는 거네 지금",
            "timestamp": timestamps[4:],
        },
    ]


def test_sentence_timestamp_words_tracks_global_word_surfaces():
    result = {
        "words": ["hello", "世", "界", "▁진짜"],
        "timestamp": [[0, 100], [110, 210], [220, 320], [330, 430]],
        "sentence_info": [
            {"timestamp": [[0, 100], [110, 210], [220, 320]]},
            {"timestamp": [[330, 430]]},
        ],
    }

    assert cli._sentence_timestamp_words(result) == [
        ["hello", "世", "界"],
        ["▁진짜"],
    ]


def test_merge_subtitle_segments_combines_explicit_word_surfaces():
    segments = [
        {
            "start": 0,
            "end": 900,
            "text": "hello,",
            "timestamp": [[0, 900]],
            "words": ["hello"],
        },
        {
            "start": 1000,
            "end": 1900,
            "text": "world",
            "timestamp": [[1000, 1900]],
            "words": ["world"],
        },
    ]

    assert cli.merge_subtitle_segments(segments) == [
        {
            "start": 0,
            "end": 1900,
            "text": "hello, world",
            "timestamp": [[0, 900], [1000, 1900]],
            "words": ["hello", "world"],
        }
    ]


def test_merge_subtitle_segments_drops_incomplete_word_surfaces():
    segments = [
        {
            "start": 0,
            "end": 900,
            "text": "hello,",
            "timestamp": [[0, 900]],
            "words": ["hello"],
        },
        {
            "start": 1000,
            "end": 1900,
            "text": "world",
            "timestamp": [[1000, 1900]],
            "words": [],
        },
    ]

    assert cli.merge_subtitle_segments(segments) == [
        {
            "start": 0,
            "end": 1900,
            "text": "hello, world",
            "timestamp": [[0, 900], [1000, 1900]],
        }
    ]


@pytest.mark.parametrize("untimed", [0, 1])
def test_merge_subtitle_segments_with_missing_token_timestamps(untimed):
    segments = [
        {"start": 0, "end": 900, "text": "hello,", "timestamp": [[0, 900]], "words": ["hello"]},
        {"start": 1000, "end": 1900, "text": "world", "timestamp": [[1000, 1900]], "words": ["world"]},
    ]
    segments[untimed]["timestamp"] = None

    assert cli.merge_subtitle_segments(segments) == [
        {
            "start": 0,
            "end": 1900,
            "text": "hello, world",
            "timestamp": segments[1 - untimed]["timestamp"],
        }
    ]


def test_merge_subtitle_segments_keeps_chinese_words_and_balances_long_source():
    text = (
        "百分之九十九看过寄生虫的人都极易忽略一个藏着阶级真相与人性褶皱的细节"
        "当金家母亲钟书成为朴家保姆后他给正在辅导多会英语的儿子基语送水果时"
        "不仅毫无顾忌的未敲门还轻易的偷偷扭了一下儿子的耳朵可转身给辅导多送的"
        "女儿基婷送水果时却被基婷厉声斥责质问他为何不敲门就擅自闯入这段看似"
        "无关紧要的日常是凤俊浩用极简镜头精准刻画人物特质阶级心里的神来之笔"
        "基婷斥责母亲从"
    )
    timestamps = [[index * 180, index * 180 + 120] for index in range(len(text))]

    cues = cli.merge_subtitle_segments(
        [
            {
                "start": timestamps[0][0],
                "end": timestamps[-1][1],
                "text": text,
                "timestamp": timestamps,
            }
        ]
    )

    assert "".join(cue["text"] for cue in cues) == text
    assert all(len(cue["text"]) <= 42 for cue in cues)
    assert all(cue["end"] - cue["start"] <= 8000 for cue in cues)
    assert min(len(cue["text"]) for cue in cues) >= 24

    boundaries = {
        "".join(cue["text"] for cue in cues[:index])
        for index in range(1, len(cues))
    }
    for phrase in ("成为", "扭了一下", "无关紧要", "神来之笔"):
        start = text.index(phrase)
        assert not any(start < len(boundary) < start + len(phrase) for boundary in boundaries)


def test_merge_subtitle_segments_avoids_single_character_phrase_breaks():
    phrase = "钟书成为朴家保姆后他轻易的偷偷扭了一下儿子的耳朵"
    text = phrase * 4
    timestamps = [[index * 180, index * 180 + 120] for index in range(len(text))]

    cues = cli.merge_subtitle_segments(
        [{"start": 0, "end": timestamps[-1][1], "text": text, "timestamp": timestamps}]
    )

    boundary_offsets = []
    offset = 0
    for cue in cues[:-1]:
        offset += len(cue["text"])
        boundary_offsets.append(offset)

    search_from = 0
    while True:
        phrase_start = text.find("扭了一下", search_from)
        if phrase_start < 0:
            break
        assert not any(
            phrase_start < boundary < phrase_start + len("扭了一下")
            for boundary in boundary_offsets
        )
        search_from = phrase_start + 1


def test_subtitle_break_weights_warns_once_without_jieba(monkeypatch):
    text = "钟书成为朴家保姆后他轻易的偷偷扭了一下儿子的耳朵"
    token_spans = [[index, index + 1] for index in range(len(text))]
    monkeypatch.setattr(cli, "_SUBTITLE_WORD_BOUNDARY_FALLBACK_WARNED", False, raising=False)

    with (
        patch.dict(sys.modules, {"jieba": None}),
        patch("logging.warning") as warning,
    ):
        first = cli._subtitle_break_weights(text, token_spans)
        second = cli._subtitle_break_weights(text, token_spans)

    assert first == second == {len(token_spans): 0.0}
    assert warning.call_count == 1
    assert "jieba" in warning.call_args[0][0]


@pytest.mark.parametrize("hint, prompt", [
    ("ar", "阿拉伯语"), ("ko", "韩文"), ("tl", "菲律宾语"), ("auto", None)
])
def test_mlt_cli_language_and_vad(tmp_path, monkeypatch, capsys, hint, prompt):
    audio = tmp_path / "sample.wav"
    audio.touch()
    monkeypatch.setattr(sys, "argv", [
        "funasr", str(audio), "--model", "fun-asr-mlt-nano", "--hub", "hf",
        "--device", "cpu", "--language", hint, "-f", "json",
    ])
    with patch("funasr.AutoModel", DummyAutoModel):
        cli.main()
    model = DummyAutoModel.instances[-1]
    assert model.kwargs["model"] == "FunAudioLLM/Fun-ASR-MLT-Nano-2512"
    assert model.kwargs["vad_model"] == "fsmn-vad"
    assert model.kwargs["vad_kwargs"]["max_single_segment_time"] == 30000
    assert "punc_model" not in model.kwargs
    assert model.generate_kwargs.get("language") == prompt
    assert model.generate_kwargs["sentence_timestamp"] == "vad"
    assert model.generate_kwargs["llm_kwargs"] == {"do_sample": False}
    assert json.loads(capsys.readouterr().out)["language"] == hint


def test_mlt_cli_rejects_unsupported_language_before_loading(tmp_path, monkeypatch, capsys):
    audio = tmp_path / "clip.wav"
    audio.touch()
    monkeypatch.setattr(sys, "argv", [
        "funasr", str(audio), "-m", "fun-asr-mlt-nano", "-l", "ru",
    ])
    with patch("funasr.AutoModel") as model, pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 2
    model.assert_not_called()
    assert "Unsupported language" in capsys.readouterr().err


def test_mlt_subtitles_use_speech_intervals(tmp_path, monkeypatch, capsys):
    audio = tmp_path / "ar.wav"
    audio.touch()
    monkeypatch.setattr(sys, "argv", [
        "funasr", str(audio), "-m", "fun-asr-mlt-nano", "-l", "ar", "-f", "srt",
    ])
    with patch("funasr.AutoModel") as load:
        model = load.return_value
        model.generate.return_value = [{"text": "أهلاً، كيف حالك؟", "sentence_info": [
            {"start": 120, "end": 1420, "text": "أهلاً، كيف حالك؟"},
        ]}]
        cli.main()
        assert model.generate.call_args.kwargs["sentence_timestamp"] == "vad"
    assert "00:00:00,120 --> 00:00:01,420\nأهلاً، كيف حالك؟" in capsys.readouterr().out
    assert cli._format_output("", [], [], "srt", str(audio), "fun-asr-mlt-nano", "ar", 0) == ""

@pytest.mark.parametrize("fmt", ["text", "json", "srt", "vtt", "tsv"])
def test_cli_speakers_hint_exports_labels_without_changing_words(tmp_path, monkeypatch, capsys, fmt):
    files = [tmp_path / "interview.wav", tmp_path / "second.wav"]
    for f in files:
        f.touch()
    monkeypatch.setattr(sys, "argv", [
        "funasr", *map(str, files), "--speakers", "2", "-f", fmt, "-o", str(tmp_path)
    ])
    with patch("funasr.AutoModel") as model:
        model.return_value.generate.return_value = [{
            "text": "Hi there!",
            "sentence_info": [
                {"start": 0, "end": 450, "text": "<|en|>Hi", "spk": 0},
                {"start": 450, "end": 1400, "sentence": "there!", "spk": 1},
            ],
        }]
        cli.main()

    config = model.call_args.kwargs
    assert config["spk_model"] == "cam++"
    assert config["spk_mode"] == "vad_segment" and "punc_model" not in config
    assert config["vad_kwargs"]["max_end_silence_time"] == 350
    assert "max_end_silence_time" not in cli.MODEL_CONFIGS["sensevoice"]["vad_kwargs"]
    calls = model.return_value.generate.call_args_list
    assert [c.kwargs["preset_spk_num"] for c in calls] == [2, 2]
    assert not capsys.readouterr().out
    for f in files:
        result = f.with_suffix("." + ("txt" if fmt == "text" else fmt)).read_text("utf-8")
        if fmt == "json":
            data = json.loads(result)
            assert data["text"] == "Hi there!"
            assert [(s["speaker"], s["text"]) for s in data["segments"]] == [(0, "Hi"), (1, "there!")]
        elif fmt == "srt":
            assert result.splitlines() == [
                "1", "00:00:00,000 --> 00:00:00,450", "[Speaker 0] Hi", "",
                "2", "00:00:00,450 --> 00:00:01,400", "[Speaker 1] there!",
            ]
        elif fmt == "vtt":
            assert result.splitlines() == [
                "WEBVTT", "", "00:00:00.000 --> 00:00:00.450", "[Speaker 0] Hi", "",
                "00:00:00.450 --> 00:00:01.400", "[Speaker 1] there!",
            ]
        elif fmt == "tsv":
            assert result.splitlines() == [
                "start\tend\tspeaker\ttext", "0.000\t0.450\t0\tHi", "0.450\t1.400\t1\tthere!",
            ]
        else:
            assert result.splitlines() == ["[Speaker 0] Hi", "[Speaker 1] there!"]


@pytest.mark.parametrize("count", ["0", "-1", "16", "two", "1.4"])
def test_cli_rejects_invalid_speaker_counts_before_loading(tmp_path, monkeypatch, capsys, count):
    audio = tmp_path / "test.wav"
    audio.touch()
    monkeypatch.setattr(sys, "argv", ["funasr", str(audio), "--speakers", count])
    with patch("funasr.AutoModel") as model, pytest.raises(SystemExit) as exc:
        cli.main()
    model.assert_not_called()
    assert exc.value.code == 2
    assert "1-15" in capsys.readouterr().err


@pytest.mark.parametrize("options, expected", [
    (["--spk"], "Hello\n"),
    (["--speakers", "auto"], "[Speaker 0] Hello\n"),
    (["--speakers", "2"], "[Speaker 0] Hello\n"),
])
def test_speaker_mode_preserves_legacy_text_and_warns_on_mismatch(tmp_path, monkeypatch, capsys, options, expected):
    audio = tmp_path / "short.wav"
    audio.touch()
    monkeypatch.setattr(sys, "argv", ["funasr", str(audio), *options])
    with patch("funasr.AutoModel") as model:
        model.return_value.generate.return_value = [{
            "text": "Hello", "sentence_info": [{"text": "Hello", "spk": 0}],
        }]
        cli.main()
    output = capsys.readouterr()
    assert output.out == expected
    assert ("requested 2" in output.err) == ("2" in options)
    assert ("max_end_silence_time" in model.call_args.kwargs["vad_kwargs"]) == ("--speakers" in options)
    if "2" not in options:
        assert "preset_spk_num" not in model.return_value.generate.call_args.kwargs


@pytest.mark.parametrize("fmt", ["text", "srt", "tsv"])
def test_speakers_handles_silence_and_missing_labels(tmp_path, monkeypatch, capsys, fmt):
    audio = tmp_path / "interview.wav"
    audio.touch()
    monkeypatch.setattr(sys, "argv", ["funasr", str(audio), "--speakers", "auto", "-f", fmt])
    with patch("funasr.AutoModel") as model:
        model.return_value.generate.return_value = [{"text": "", "sentence_info": []}]
        cli.main()
        assert capsys.readouterr().out.strip() == ("start\tend\tspeaker\ttext" if fmt == "tsv" else "")
        model.return_value.generate.return_value = [{"text": "Hello", "sentence_info": [
            {"start": 0, "end": 500, "text": "Hello", "spk": None},
        ]}]
        cli.main()
        output = capsys.readouterr()
        assert "Hello" in output.out and "[Speaker" not in output.out
        assert "speaker labels" in output.err
        if fmt == "tsv":
            assert output.out.splitlines()[1] == "0.000\t0.500\t\tHello"




@pytest.mark.parametrize("fmt", ["text", "srt", "vtt", "tsv", "json"])
def test_split_channels_keeps_the_call_clock(tmp_path, monkeypatch, capsys, fmt):
    import numpy as np
    import soundfile as sf

    audio = tmp_path / "call.wav"
    samples = np.zeros((8000, 2), dtype="float32")
    samples[100:300, 0] = 0.25
    samples[1200:3500, 1] = -0.5
    sf.write(audio, samples, 8000)
    monkeypatch.setattr(sys, "argv", [
        "funasr", str(audio), "--split-channels", "--timestamps", "--device", "cpu",
        "--language", "en", "--hotwords", "Paris, Tokyo", "-f", fmt,
    ])
    with patch("funasr.AutoModel") as factory:
        factory.return_value.generate.side_effect = [
            [{"text": "Hi. Yes.", "sentence_info": [
                {"start": 0, "end": 300, "text": "<|en|>Hi", "timestamp": [[0, 300]]},
                {"start": 450, "end": 900, "text": "Yes."},
            ]}],
            [{"text": "OK", "sentence_info": [{"start": 100, "end": 420, "sentence": "OK"}]}],
        ]
        cli.main()
    factory.assert_called_once()
    assert "spk_model" not in factory.call_args.kwargs
    calls = factory.return_value.generate.call_args_list
    assert len(calls) == 2
    for i, call in enumerate(calls):
        kw = call.kwargs
        assert kw["fs"] == 8000 and kw["input"].flags.c_contiguous
        assert kw["sentence_timestamp"] == "vad" and kw["language"] == "en"
        assert kw["hotwords"] == ["Paris", "Tokyo"]
        np.testing.assert_array_equal(kw["input"], samples[:, i])
    out = capsys.readouterr().out
    if fmt == "json":
        data = json.loads(out)
        assert data["text"] == "Hi\nOK\nYes."
        assert [(s["channel"], s["text"], s["start"]) for s in data["segments"]] == [
            ("L", "Hi", 0), ("R", "OK", 100), ("L", "Yes.", 450),
        ]
        assert data["segments"][0]["timestamp"] == [[0, 300]]
        assert "timestamps" not in data
    elif fmt == "tsv":
        assert out.splitlines() == [
            "start\tend\tchannel\ttext", "0.000\t0.300\tL\tHi",
            "0.100\t0.420\tR\tOK", "0.450\t0.900\tL\tYes.",
        ]
    elif fmt == "srt":
        assert out.strip().split("\n\n") == [
            "1\n00:00:00,000 --> 00:00:00,300\n[L] Hi",
            "2\n00:00:00,100 --> 00:00:00,420\n[R] OK",
            "3\n00:00:00,450 --> 00:00:00,900\n[L] Yes.",
        ]
    elif fmt == "vtt":
        assert out.strip().split("\n\n") == [
            "WEBVTT",
            "00:00:00.000 --> 00:00:00.300\n[L] Hi",
            "00:00:00.100 --> 00:00:00.420\n[R] OK",
            "00:00:00.450 --> 00:00:00.900\n[L] Yes.",
        ]
    else:
        assert out.splitlines() == ["[L] Hi", "[R] OK", "[L] Yes."]


def test_split_channels_silent_tracks_and_multiple_files(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    both, right, empty = [tmp_path / name for name in ("both.wav", "right.wav", "empty.wav")]
    audio = np.full((16000, 2), 0.5, dtype="float32")
    sf.write(both, audio, 16000)
    audio[:, 0] = 0
    sf.write(right, audio, 16000)
    sf.write(empty, np.zeros_like(audio), 16000)
    monkeypatch.setattr(sys, "argv", [
        "funasr", str(both), str(right), str(empty), "--split-channels",
        "--model", "fun-asr-nano", "--hotwords", "Paris", "-f", "srt", "-o", str(tmp_path),
    ])
    with patch("funasr.AutoModel") as factory:
        factory.return_value.generate.return_value = [{
            "text": "OK", "sentence_info": [{"start": 0, "end": 300, "text": "OK"}],
        }]
        cli.main()
    factory.assert_called_once()
    assert factory.return_value.generate.call_count == 3
    assert [line for line in both.with_suffix(".srt").read_text().splitlines() if line.startswith("[")] == [
        "[L] OK", "[R] OK",
    ]
    assert right.with_suffix(".srt").read_text().strip().endswith("[R] OK")
    assert empty.with_suffix(".srt").read_text() == ""


@pytest.mark.parametrize("channels", [1, 3])
def test_split_channels_checks_all_files_before_loading(tmp_path, monkeypatch, capsys, channels):
    import numpy as np
    import soundfile as sf

    good, bad = tmp_path / "first.wav", tmp_path / "second.wav"
    sf.write(good, np.zeros((8000, 2)), 8000)
    sf.write(bad, np.zeros((8000, channels)), 8000)
    monkeypatch.setattr(sys, "argv", ["funasr", str(good), str(bad), "--split-channels"])
    with patch("funasr.AutoModel") as factory, pytest.raises(SystemExit) as exc:
        cli.main()
    factory.assert_not_called()
    assert exc.value.code != 0
    err = capsys.readouterr().err
    assert "second.wav" in err and "two channels" in err


@pytest.mark.parametrize("options", [["--spk"], ["--speakers", "2"]])
def test_split_channels_conflicts_with_diarization(monkeypatch, capsys, options):
    monkeypatch.setattr(sys, "argv", ["funasr", "call.wav", "--split-channels", *options])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err



def test_split_channels_paraformer_keeps_punctuation_and_silent_detection(tmp_path, monkeypatch, capsys):
    import numpy as np
    import soundfile as sf

    audio = tmp_path / "quiet.wav"
    sf.write(audio, np.ones((800, 2)) * 0.001, 8000)
    monkeypatch.setattr(sys, "argv", [
        "funasr", str(audio), "--split-channels", "--model", "paraformer", "-f", "tsv",
    ])
    with patch("funasr.AutoModel") as factory:
        factory.return_value.generate.side_effect = [[], [{"text": "", "sentence_info": []}]]
        cli.main()
    assert factory.call_args.kwargs["punc_model"] == "ct-punc"
    assert factory.return_value.generate.call_args.kwargs["sentence_timestamp"] is True
    assert capsys.readouterr().out.strip() == "start\tend\tchannel\ttext"


@pytest.mark.parametrize("kind", ["corrupt", "nonfinite", "untimed"])
def test_split_channels_never_writes_a_partial_file(tmp_path, monkeypatch, capsys, kind):
    import numpy as np
    import soundfile as sf

    audio = tmp_path / "call.wav"
    output = tmp_path / "call.srt"
    output.write_bytes(b"previous")
    if kind == "corrupt":
        audio.write_bytes(b"invalid audio")
    else:
        samples = np.ones((800, 2), dtype="float32") * 0.1
        if kind == "nonfinite":
            samples[-1, -1] = np.nan
        sf.write(audio, samples, 8000, subtype="FLOAT")
    monkeypatch.setattr(sys, "argv", ["funasr", str(audio), "--split-channels", "-f", "srt", "-o", str(tmp_path)])
    with patch("funasr.AutoModel") as factory, pytest.raises(SystemExit) as exc:
        factory.return_value.generate.side_effect = [
            [{"text": "Hi", "sentence_info": [{"start": 0, "end": 100, "text": "Hi"}]}],
            [{"text": "There"}],
        ]
        cli.main()
    assert exc.value.code != 0
    assert "call.wav" in (str(exc.value) + capsys.readouterr().err)
    assert output.read_bytes() == b"previous"
    if kind != "untimed":
        factory.return_value.generate.assert_not_called()



@pytest.mark.parametrize(
    "fmt,ext",
    [("srt", "srt"), ("vtt", "vtt"), ("text", "txt"), ("json", "json"), ("tsv", "tsv")],
)
@pytest.mark.parametrize("pair", [("clip.mp4", "clip.webm"), ("a/clip.wav", "b/clip.wav")])
def test_batch_rejects_duplicate_output_before_transcription(tmp_path, capsys, fmt, ext, pair):
    paths = [tmp_path / name for name in ("first.wav", *pair)]
    for path in paths:
        path.parent.mkdir(exist_ok=True)
        path.touch()
    out = tmp_path / "subs"
    argv = ["funasr", *map(str, paths), "-f", fmt, "-o", str(out)]
    with patch.object(sys, "argv", argv), patch.object(cli, "_transcribe") as transcribe:
        with pytest.raises(SystemExit) as error:
            cli.main()
    assert error.value.code == 2
    transcribe.assert_not_called()
    assert not out.exists()
    message = capsys.readouterr().err
    for path in [*paths[1:], out / f"clip.{ext}"]:
        assert str(path) in message


def test_same_stem_allowed_when_printing_transcripts(tmp_path):
    paths = [tmp_path / name for name in ("clip.mp4", "clip.webm")]
    for path in paths:
        path.touch()
    with patch.object(sys, "argv", ["funasr", *map(str, paths)]), patch.object(cli, "_transcribe") as run:
        cli.main()
    run.assert_called_once()
