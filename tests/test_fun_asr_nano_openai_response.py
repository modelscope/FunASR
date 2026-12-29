import importlib.util
import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient


REPO_ROOT = Path(__file__).resolve().parents[1]
SERVICE_PATH = (
    REPO_ROOT
    / "examples"
    / "industrial_data_pretraining"
    / "fun_asr_nano"
    / "serve_vllm.py"
)


def load_service_module(monkeypatch):
    funasr_stub = types.ModuleType("funasr")
    funasr_stub.AutoModel = object
    funasr_stub.__path__ = [str(REPO_ROOT / "funasr")]

    nano_stub = types.ModuleType("funasr.models.fun_asr_nano.inference_vllm")
    nano_stub.FunASRNanoVLLM = object

    vad_stub = types.ModuleType("funasr.models.fsmn_vad_streaming.dynamic_vad")
    vad_stub.DynamicStreamingVAD = object

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "funasr", funasr_stub)
    monkeypatch.setitem(sys.modules, "funasr.models", types.ModuleType("funasr.models"))
    monkeypatch.setitem(
        sys.modules,
        "funasr.models.fun_asr_nano",
        types.ModuleType("funasr.models.fun_asr_nano"),
    )
    monkeypatch.setitem(
        sys.modules, "funasr.models.fun_asr_nano.inference_vllm", nano_stub
    )
    monkeypatch.setitem(
        sys.modules,
        "funasr.models.fsmn_vad_streaming",
        types.ModuleType("funasr.models.fsmn_vad_streaming"),
    )
    monkeypatch.setitem(
        sys.modules, "funasr.models.fsmn_vad_streaming.dynamic_vad", vad_stub
    )

    module_name = "serve_vllm_under_test"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, SERVICE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_openai_verbose_json_keeps_segment_speaker(monkeypatch):
    module = load_service_module(monkeypatch)

    response = module.build_openai_verbose_json(
        {
            "duration": 1.2,
            "text": "hello",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.2,
                    "text": "hello",
                    "words": [{"word": "hello", "start": 0.0, "end": 1.2}],
                    "speaker": "SPK0",
                }
            ],
        },
        language="en",
    )

    assert response["segments"][0]["speaker"] == "SPK0"


def test_process_audio_downmixes_stereo_before_resampling(monkeypatch):
    module = load_service_module(monkeypatch)
    captured = {}

    librosa_stub = types.ModuleType("librosa")

    def fake_resample(audio, orig_sr, target_sr):
        assert audio.ndim == 1
        captured["resample_input"] = audio.copy()
        assert orig_sr == 8000
        assert target_sr == 16000
        return np.repeat(audio, 2)

    librosa_stub.resample = fake_resample
    monkeypatch.setitem(sys.modules, "librosa", librosa_stub)

    class EngineStub:
        def generate(self, inputs, **kwargs):
            captured["engine_input"] = inputs[0]
            return [{"text": "ok"}]

    module._engine = EngineStub()
    stereo_audio = np.column_stack(
        [np.zeros(8000, dtype=np.float32), np.ones(8000, dtype=np.float32)]
    )

    result = module.process_audio(
        stereo_audio,
        sr=8000,
        use_vad=False,
        use_spk=False,
        use_timestamp=False,
    )

    assert np.allclose(captured["resample_input"], 0.5)
    assert captured["engine_input"].shape == (16000,)
    assert np.allclose(captured["engine_input"], 0.5)
    assert result["duration"] == 1.0
    assert result["text"] == "ok"


def test_load_engine_limits_vad_segments_to_30_seconds(monkeypatch):
    module = load_service_module(monkeypatch)
    captured = {}

    class EngineFactoryStub:
        @classmethod
        def from_pretrained(cls, **kwargs):
            return object()

    def auto_model_stub(**kwargs):
        captured.update(kwargs)
        return object()

    module.FunASRNanoVLLM = EngineFactoryStub
    module.AutoModel = auto_model_stub
    module._engine = None
    module.load_engine(
        types.SimpleNamespace(
            model="fun-asr-nano",
            hub="ms",
            device="cpu",
            dtype="bf16",
            max_model_len=4096,
            gpu_memory_utilization=0.5,
            vad_model="fsmn-vad",
            spk_model="",
        )
    )

    assert captured["max_single_segment_time"] == 30000


@pytest.mark.parametrize("endpoint", ["/asr", "/v1/audio/transcriptions"])
@pytest.mark.parametrize("timestamp", [True, False])
@pytest.mark.parametrize(
    "text, tokens, repaired, kept",
    [
        (
            "Please enter meeting code 1 1 1",
            ["Please", " enter", " meeting", " code", " 1", " 1", " 1"],
            None, 7,
        ),
        (
            "This chapter covers World War III.",
            ["This", " chapter", " covers", " World", " War", " III", "."],
            None, 7,
        ),
        (
            "We need to leave right now now now",
            ["We", " need", " to", " leave", " right", " now", " now", " now"],
            None, 8,
        ),
        (
            "Please wait wait wait for the next train.",
            "Please wait wait wait for the next train.".split(),
            None, 8,
        ),
        (
            "Please take your seat. abcabcabc",
            ["Please", "take", "your", "seat.", "abc", "abc", "abc"],
            "Please take your seat. abc", 5,
        ),
        (
            "Please take your seat. abcabcabc!",
            ["Please", "take", "your", "seat.", "abc", "abc", "abc!"],
            "Please take your seat. abc", 5,
        ),
        (
            "Please take your seat. abcabcabc now",
            ["Please", "take", "your", "seat.", "abc", "abc", "abc", "now"],
            None, 8,
        ),
        (
            "Please take your seat. abcabcabc 123",
            ["Please", "take", "your", "seat.", "abc", "abc", "abc", "123"],
            None, 8,
        ),
        (
            "Please take your seat. abcabcabc",
            ["Please", "take", "your", "seat.", "abcabcabc"],
            "Please take your seat. abc", None,
        ),
        (
            "Please take your seat. abcabcabc",
            ["Please", "take", "your", "seat.", "abc", "abc", "xyz"],
            "Please take your seat. abc", None,
        ),
    ],
    ids=["digits", "roman", "emphasis", "interior", "suffix", "punctuated-suffix", "speech-after", "number-after",
         "split-token", "mismatched-alignment"],
)
def test_http_repetition_repair(monkeypatch, endpoint, timestamp, text, tokens, repaired, kept):
    module = load_service_module(monkeypatch)
    timestamps = [
        {"token": token, "start_time": i / 10, "end_time": (i + 1) / 10}
        for i, token in enumerate(tokens)
    ]
    module._engine = types.SimpleNamespace(
        generate=lambda **kwargs: [{"text": text, "timestamps": timestamps}]
    )
    wav = io.BytesIO()
    sf.write(wav, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
    if endpoint == "/asr":
        data = {"timestamp": str(timestamp).lower()}
    else:
        data = {
            "response_format": "verbose_json",
            "timestamp_granularities": "word" if timestamp else "none",
        }
    response = TestClient(module.app).post(
        endpoint, files={"file": ("audio.wav", wav.getvalue(), "audio/wav")}, data=data
    )
    assert response.status_code == 200
    result = response.json()
    segment = result["segments"][0]
    expected = repaired if repaired and (kept is not None or not timestamp) else text
    assert result["text"] == segment["text"] == expected
    count = kept if kept is not None else len(tokens)
    if timestamp:
        assert segment["words"] == [
            {"word": ts["token"], "start": ts["start_time"], "end": ts["end_time"]}
            for ts in timestamps[:count]
        ]
    else:
        assert not segment.get("words")
    assert segment["end"] == (count / 10 if timestamp and expected != text else 1.0)
