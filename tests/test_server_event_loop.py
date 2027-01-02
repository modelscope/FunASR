"""The HTTP servers answer other requests while a transcription is running."""

import asyncio
import importlib.util
import sys
import threading
import types
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SERVERS = {
    "packaged": REPO_ROOT / "funasr" / "bin" / "_server_app.py",
    "example": REPO_ROOT / "examples" / "openai_api" / "server.py",
}


class FakeFastAPI:
    def __init__(self, *args, **kwargs):
        self.state = types.SimpleNamespace()
        self.routes = {}

    def _route(self, path):
        def decorator(func):
            self.routes[path] = func
            return func

        return decorator

    get = post = _route


class FakeHTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(detail)
        self.status_code = status_code


class Upload:
    filename = "audio.wav"

    async def read(self):
        return b"audio"


class SlowModel:
    """Block in generate() until the test releases it, and record overlapping calls."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.running = 0
        self.most_running = 0
        self.calls = 0

    def __call__(self, **kwargs):
        return self

    def generate(self, **kwargs):
        with self.lock:
            self.calls += 1
            self.running += 1
            self.most_running = max(self.most_running, self.running)
        self.started.set()
        self.release.wait(timeout=3)
        with self.lock:
            self.running -= 1
        return [{"text": "transcript"}]


@pytest.fixture(params=sorted(SERVERS))
def server(request, monkeypatch):
    # Package discovery imports _server_app. Keep the stubs local to the test module.
    import funasr

    fastapi = types.ModuleType("fastapi")
    fastapi.__path__ = []
    fastapi.FastAPI = FakeFastAPI
    fastapi.UploadFile = fastapi.Request = object
    fastapi.File = fastapi.Form = lambda *args, **kwargs: None
    fastapi.HTTPException = FakeHTTPException
    middleware = types.ModuleType("fastapi.middleware")
    middleware.__path__ = []
    cors = types.ModuleType("fastapi.middleware.cors")
    cors.CORSMiddleware = object
    responses = types.ModuleType("fastapi.responses")
    responses.JSONResponse = lambda content=None: content
    responses.PlainTextResponse = lambda content, media_type="text/plain": (content, media_type)
    model = SlowModel()
    for stub in (fastapi, middleware, cors, responses, types.ModuleType("uvicorn")):
        monkeypatch.setitem(sys.modules, stub.__name__, stub)

    spec = importlib.util.spec_from_file_location("server_under_test", SERVERS[request.param])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(funasr.__dict__, "AutoModel", model)
    if request.param == "packaged":
        app = module.create_app(device="cpu", preload_model="sensevoice")
    else:
        app = module.app
        module.load_model("sensevoice")
    return app.routes, model


class Client:
    def __init__(self):
        self.disconnected = False

    async def is_disconnected(self):
        return self.disconnected


def transcribe(routes, model="sensevoice", **options):
    options = {"language": None, "response_format": "json", **options}
    if "/asr" in routes:
        options["spk"] = False
    return routes["/v1/audio/transcriptions"](file=Upload(), model=model, **options)


def test_health_answers_during_a_transcription(server):
    routes, model = server

    async def scenario():
        request = asyncio.ensure_future(transcribe(routes))
        await asyncio.get_running_loop().run_in_executor(None, model.started.wait, 3)
        health = await routes["/health"]()
        answered_first = not request.done()
        model.release.set()
        return health, answered_first, await request

    health, answered_first, result = asyncio.run(scenario())

    assert health["status"] == "ok"
    assert answered_first
    assert result == {"text": "transcript"}


def test_unknown_model_is_rejected_during_a_transcription(server):
    routes, model = server

    async def scenario():
        request = asyncio.ensure_future(transcribe(routes))
        await asyncio.get_running_loop().run_in_executor(None, model.started.wait, 3)
        with pytest.raises(FakeHTTPException) as error:
            await transcribe(routes, model="missing")
        answered_first = not request.done()
        model.release.set()
        await request
        return error.value.status_code, answered_first

    assert asyncio.run(scenario()) == (400, True)


def test_transcriptions_do_not_overlap(server):
    routes, model = server
    model.release.set()

    async def scenario():
        return await asyncio.gather(*(transcribe(routes) for _ in range(5)))

    assert asyncio.run(scenario()) == [{"text": "transcript"}] * 5
    assert model.calls == 5
    assert model.most_running == 1


def test_a_failed_transcription_does_not_stop_the_next_one(server, monkeypatch):
    routes, model = server
    model.release.set()
    generate = model.generate
    monkeypatch.setattr(model, "generate", lambda **kwargs: 1 / 0)
    with pytest.raises((ZeroDivisionError, FakeHTTPException)):
        asyncio.run(transcribe(routes))
    monkeypatch.setattr(model, "generate", generate)
    assert asyncio.run(transcribe(routes)) == {"text": "transcript"}


def test_cancelling_a_request_keeps_the_upload_until_inference_finishes(server, monkeypatch):
    routes, model = server
    paths = []

    def generate(**kwargs):
        paths.append(Path(kwargs["input"]))
        model.started.set()
        model.release.wait(timeout=10)
        return [{"text": "transcript"}]

    monkeypatch.setattr(model, "generate", generate)

    async def scenario():
        request = asyncio.ensure_future(transcribe(routes))
        try:
            assert await asyncio.get_running_loop().run_in_executor(None, model.started.wait, 5)
            assert paths[0].read_bytes() == b"audio"
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            assert paths[0].read_bytes() == b"audio"
        finally:
            model.release.set()

        # A second request runs on the same single worker, after cleanup.
        assert await transcribe(routes) == {"text": "transcript"}
        assert not paths[0].exists()
        assert not paths[1].exists()

    asyncio.run(scenario())


@pytest.mark.parametrize("path", ["/v1/audio/transcriptions", "/asr"])
def test_a_waiting_upload_is_dropped_when_its_client_leaves(server, path):
    routes, model = server
    if path not in routes:
        pytest.skip("This server has no /asr")
    endpoint = routes[path]
    options = {"file": Upload(), "language": None}
    if path == "/asr":
        options.update(hotwords="", spk=False)
    else:
        options.update(model="sensevoice", response_format="json")
        options.update({"spk": False} if "/asr" in routes else {})

    async def scenario():
        running_client, leaving_client, waiting_client = Client(), Client(), Client()
        running = asyncio.ensure_future(transcribe(routes, request=running_client))
        try:
            assert await asyncio.get_running_loop().run_in_executor(None, model.started.wait, 3)
            leaving = asyncio.ensure_future(endpoint(request=leaving_client, **options))
            waiting = asyncio.ensure_future(transcribe(routes, request=waiting_client))
            await asyncio.sleep(0)
            # Nobody reads the first result either, but that transcription has started.
            running_client.disconnected = leaving_client.disconnected = True
            with pytest.raises(FakeHTTPException) as error:
                await asyncio.wait_for(leaving, timeout=2.5)
            assert error.value.status_code == 499
            assert not running.done() and not waiting.done()
        finally:
            model.release.set()
        return await asyncio.gather(running, waiting)

    assert asyncio.run(scenario()) == [{"text": "transcript"}] * 2
    assert model.calls == 2


def test_cancelling_a_waiting_request_drops_its_upload(server):
    routes, model = server

    async def scenario():
        running = asyncio.ensure_future(transcribe(routes))
        try:
            assert await asyncio.get_running_loop().run_in_executor(None, model.started.wait, 3)
            waiting = asyncio.ensure_future(transcribe(routes))
            await asyncio.sleep(0.1)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        finally:
            model.release.set()
        await running
        return await transcribe(routes)

    assert asyncio.run(scenario()) == {"text": "transcript"}
    assert model.calls == 2


def request_format(routes, fmt):
    return asyncio.run(routes["/v1/audio/transcriptions"](
        file=Upload(), model="whisper-1", language=None, response_format=fmt
    ))


def test_verbose_json_uses_audio_duration_and_sensevoice_vad_times(server, monkeypatch):
    import soundfile

    routes, model = server
    calls = []

    def info(path):
        assert Path(path).read_bytes() == b"audio"
        return types.SimpleNamespace(duration=7.125)

    def generate(**kwargs):
        calls.append(kwargs)
        return [{
            "text": "<|en|>One two",
            "sentence_info": [
                {"start": 250, "end": 1250, "sentence": "<|en|>One"},
                {"start": 5010, "end": 6100, "text": "two", "spk": 0},
            ],
        }]

    monkeypatch.setattr(soundfile, "info", info)
    monkeypatch.setattr(model, "generate", generate)
    result = request_format(routes, "verbose_json")
    assert result["duration"] == 7.125
    assert calls[0]["sentence_timestamp"] == "vad"
    assert [(s["start"], s["end"], s["text"]) for s in result["segments"]] == [
        (0.25, 1.25, "One"), (5.01, 6.1, "two"),
    ]
    assert result["segments"][1]["speaker"] == 0
    if "/asr" not in routes:
        assert result["inference_time"] >= 0


def test_verbose_json_without_timing_keeps_native_model_options(server, monkeypatch):
    routes, model = server
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return [{"text": "", "sentence_info": []}]

    monkeypatch.setattr(model, "generate", generate)
    result = asyncio.run(routes["/v1/audio/transcriptions"](
        file=Upload(), model="moss-transcribe-diarize", language=None, response_format="verbose_json"
    ))
    assert "sentence_timestamp" not in calls[0]
    assert result["duration"] == 0
    assert result["segments"] == []


def test_subtitle_formats_use_real_segment_times_and_keep_json_unchanged(server, monkeypatch):
    routes, model = server
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return [{
            "text": "<|en|>One & two",
            "sentence_info": [
                {"start": 1678, "end": 2360, "text": "two"},
                {"start": 40, "end": 1750, "spk": 0, "sentence": "<|en|>One &"},
            ],
        }]

    monkeypatch.setattr(model, "generate", generate)
    assert request_format(routes, "srt") == (
        "1\n00:00:00,040 --> 00:00:01,750\n[Speaker 0] One &\n\n"
        "2\n00:00:01,678 --> 00:00:02,360\ntwo\n",
        "application/x-subrip; charset=utf-8",
    )
    assert request_format(routes, "vtt") == (
        "WEBVTT\n\n00:00:00.040 --> 00:00:01.750\n[Speaker 0] One &amp;\n\n"
        "00:00:01.678 --> 00:00:02.360\ntwo\n",
        "text/vtt",
    )
    assert request_format(routes, "text") == ("One & two", "text/plain")
    assert request_format(routes, "json") == {"text": "One & two"}
    assert [call.get("sentence_timestamp") for call in calls] == ["vad", "vad", None, None]


def test_silent_subtitle_response(server, monkeypatch):
    routes, model = server
    monkeypatch.setattr(model, "generate", lambda **kw: [{"text": "<|nospeech|>"}])
    assert request_format(routes, "srt")[0] == ""
    assert request_format(routes, "vtt")[0] == "WEBVTT\n\n"


def test_untimed_speech_uses_one_cue_for_the_recording(server, monkeypatch):
    import soundfile

    routes, model = server
    text = "a long transcript. " * 8
    monkeypatch.setattr(model, "generate", lambda **kw: [{"text": text}])
    monkeypatch.setattr(soundfile, "info", lambda path: types.SimpleNamespace(duration=12.345))
    assert request_format(routes, "srt")[0] == f"1\n00:00:00,000 --> 00:00:12,345\n{text.strip()}\n"


def test_untimed_speech_without_a_duration_returns_422(server, monkeypatch):
    routes, model = server
    monkeypatch.setattr(model, "generate", lambda **kw: [{"text": "untimed"}])
    with pytest.raises(FakeHTTPException) as error:
        request_format(routes, "vtt")
    assert error.value.status_code == 422


def test_subtitles_do_not_silently_drop_untimed_speech(server, monkeypatch):
    routes, model = server
    row = {"text": "A B", "sentence_info": [
        {"start": 120, "end": 930, "text": "A"}, {"text": "B"},
    ]}
    monkeypatch.setattr(model, "generate", lambda **kw: [row])
    with pytest.raises(FakeHTTPException) as error:
        request_format(routes, "srt")
    assert error.value.status_code == 422
