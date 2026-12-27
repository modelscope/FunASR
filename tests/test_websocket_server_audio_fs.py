"""Client sample rate and ASR options in runtime/python/websocket/funasr_wss_server.py.

The websocket protocol (runtime/docs/websocket_protocol.md) sends ``audio_fs``
with PCM audio, and its real-time recognition takes 8000 and 16000 Hz.
funasr_wss_client.py sends the sample rate of its WAV file or its --audio_fs,
and the HTML5 client the sample rate of its WAV file. The C++ servers resample
that audio to the model's rate. The Python server used ``audio_fs`` only to time
the frames, and gave AutoModel the PCM frames without it, so its models read
8 kHz audio as 16 kHz audio. AutoModel reads PCM input at the ``fs`` it is given
(16000 by default) and resamples it to the model's rate.
"""

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVER_PATH = ROOT / "runtime/python/websocket/funasr_wss_server.py"


class FakeWebSocket:
    def __init__(self, incoming):
        self.incoming = iter(incoming)
        self.sent = []
        self.path = None

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.incoming)
        except StopIteration:
            raise StopAsyncIteration

    async def send(self, message):
        self.sent.append(message)

    async def close(self):
        pass


@pytest.fixture
def server(monkeypatch):
    for name in ("websockets", "scipy", "torch"):
        pytest.importorskip(name)
    # The server builds its models with AutoModel when it is imported.
    fake_funasr = types.ModuleType("funasr")
    fake_funasr.AutoModel = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)
    monkeypatch.setattr(sys, "argv", [str(SERVER_PATH)])
    spec = importlib.util.spec_from_file_location("funasr_wss_server_audio_fs", SERVER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    module.EXECUTOR.shutdown(wait=True)


def _model_calls(server, audio_fs=None, **options):
    """Stream 1.2 s of audio in 2pass mode and record the options each model receives."""
    calls = {"vad": [], "online": [], "offline": [], "speaker": []}

    def model(name, result):
        def generate(input, **kwargs):
            calls[name].append(kwargs)
            return [result]

        return SimpleNamespace(generate=generate)

    embedding = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: [1.0, 0.0]))
    server.model_vad = model("vad", {"value": []})
    server.model_asr_streaming = model("online", {"text": "online"})
    server.model_asr = model("offline", {"text": "offline"})
    server.get_speaker_db_cached = lambda *args, **kwargs: {"demo": [1.0, 0.0]}
    server.model_sv = model("speaker", {"spk_embedding": [embedding]})
    server.model_punc = None
    config = {
        "mode": "2pass",
        "chunk_size": [5, 10, 5],
        "chunk_interval": 10,
        "wav_name": "demo",
        "is_speaking": True,
    }
    config.update(options)
    if audio_fs is not None:
        config["audio_fs"] = audio_fs
    # 60 ms of PCM16 per frame, as funasr_wss_client.py sends with these options.
    frame_rate = audio_fs if isinstance(audio_fs, int) and audio_fs > 0 else 16000
    frame = b"\x01\x00" * (frame_rate * 60 // 1000)
    websocket = FakeWebSocket(
        [
            json.dumps(config),
            *[frame] * 20,
            json.dumps({"is_speaking": False, "is_end": True}),
        ]
    )

    asyncio.run(server.ws_serve(websocket))

    assert json.loads(websocket.sent[-1])["is_final"] is True
    assert all(calls.values())
    return calls


def _model_rates(server, audio_fs):
    # AutoModel reads PCM input at 16000 Hz unless it is given fs.
    calls = _model_calls(server, audio_fs)
    return {name: [kw.get("fs", 16000) for kw in group] for name, group in calls.items()}


@pytest.mark.parametrize(
    "audio_fs, expected",
    [
        # funasr_wss_client.py --audio_in with an 8 kHz WAV file, or --audio_fs 8000
        (8000, 8000),
        (16000, 16000),
        # The microphone mode of funasr_wss_client.py sends 16 kHz audio without audio_fs.
        (None, 16000),
    ],
)
def test_models_read_pcm_at_the_client_sample_rate(server, audio_fs, expected):
    rates = _model_rates(server, audio_fs)
    # VAD and online ASR read every frame; offline ASR and the speaker model the whole input.
    assert all(rates.values())
    assert {name: set(calls) for name, calls in rates.items()} == {
        name: {expected} for name in rates
    }


@pytest.mark.parametrize("audio_fs", [44100, 48000, 22050])
def test_wav_sample_rates_reach_the_models(server, audio_fs):
    # The bundled clients send the rate of the WAV file they stream.
    rates = _model_rates(server, audio_fs)
    assert {name: set(calls) for name, calls in rates.items()} == {
        name: {audio_fs} for name in rates
    }


@pytest.mark.parametrize("audio_fs", [0, -8000, 44101, "8k"])
def test_unsupported_audio_fs_keeps_the_models_at_16000(server, audio_fs):
    # 0 or a negative rate would make every model call fail, and a rate such as
    # 44101 would make the resampler build a very large kernel on every call.
    rates = _model_rates(server, audio_fs)
    assert all(rates.values())
    assert {name: set(calls) for name, calls in rates.items()} == {name: {16000} for name in rates}


def test_every_model_call_names_its_sample_rate(server):
    # A connection without audio_fs still passes fs, so it never reads its audio at
    # another connection's rate through the shared models' settings.
    calls = _model_calls(server)
    assert all("fs" in kw for group in calls.values() for kw in group)


@pytest.mark.parametrize("itn", [True, False])
def test_itn_reaches_only_asr_in_both_passes(server, itn):
    calls = _model_calls(server, itn=itn)
    for name in ("online", "offline"):
        assert all(kw["use_itn"] is itn for kw in calls[name])
    for name in ("vad", "speaker"):
        assert all("use_itn" not in kw for kw in calls[name])


@pytest.mark.parametrize("options", [{}, {"itn": "false"}, {"itn": None}])
def test_missing_or_non_boolean_itn_leaves_model_defaults(server, options):
    calls = _model_calls(server, **options)
    assert all("use_itn" not in kw for group in calls.values() for kw in group)


def test_speaker_model_follows_database_reload(server, tmp_path, monkeypatch):
    database = tmp_path / "speaker_db.json"
    server.SPEAKER_DB_PATH = database
    assert server.model_sv is None
    now = 100
    monkeypatch.setattr(server, "time", SimpleNamespace(time=lambda: now))
    calls = []

    def load(**kwargs):
        calls.append(kwargs["model"])
        embedding = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: [1.0, 0.0]))
        return SimpleNamespace(generate=lambda **kw: [{"spk_embedding": [embedding]}])

    monkeypatch.setattr(server, "AutoModel", load)
    match = server._sv_and_match_sync
    assert match(b"audio", 5) == ("unknown", 0.0)
    database.write_text("{}")
    now += 5
    assert match(b"audio", 5) == ("unknown", 0.0)
    assert calls == []

    database.write_text(json.dumps({"demo": [1.0, 0.0]}))
    now += 5
    assert match(b"audio", 5) == ("demo", 1.0)
    assert match(b"audio", 5) == ("demo", 1.0)
    assert calls == ["iic/speech_campplus_sv_zh-cn_16k-common"]

    database.unlink()
    now += 5
    assert match(b"audio", 5) == ("unknown", 0.0)


def test_concurrent_speaker_requests_share_initialization(server, monkeypatch):
    import threading
    import time

    calls = []
    server.get_speaker_db_cached = lambda *args, **kwargs: {"demo": [1.0, 0.0]}
    start = threading.Barrier(2, timeout=5)

    def load(**kwargs):
        calls.append(kwargs["model"])
        time.sleep(0.05)
        embedding = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: [1.0, 0.0]))
        return SimpleNamespace(generate=lambda **kw: [{"spk_embedding": [embedding]}])

    def match():
        start.wait()
        return server._sv_and_match_sync(b"audio", 5)

    monkeypatch.setattr(server, "AutoModel", load)
    jobs = [server.EXECUTOR.submit(match) for _ in range(2)]
    assert [job.result(timeout=10) for job in jobs] == [("demo", 1.0)] * 2
    assert len(calls) == 1
