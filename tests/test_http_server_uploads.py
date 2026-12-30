"""runtime/python/http/server.py must not keep the recordings it receives."""

import asyncio
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest


SERVER = Path(__file__).resolve().parents[1] / "runtime" / "python" / "http" / "server.py"


class FakeFastAPI:
    def __init__(self, *args, **kwargs):
        pass

    def post(self, path):
        return lambda func: func


class FakeFile:
    """The part of an aiofiles file that the server uses."""

    def __init__(self, path, mode):
        self.path = path

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def write(self, content):
        Path(self.path).write_bytes(content)


class Upload:
    filename = "audio.wav"

    async def read(self):
        return b"recording"


class FakeFFmpeg(types.ModuleType):
    """Return the bytes of the uploaded file, or fail like a broken recording."""

    def __init__(self, broken):
        super().__init__("ffmpeg")
        self.broken = broken

    def input(self, path, **kwargs):
        self.content = Path(path).read_bytes()
        return self

    def output(self, *args, **kwargs):
        return self

    def run(self, **kwargs):
        if self.broken:
            raise RuntimeError("ffmpeg error")
        return self.content, b""


def _load(monkeypatch, temp_dir, broken, generate):
    def module(name, **attributes):
        result = types.ModuleType(name)
        result.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, result)

    logger = types.SimpleNamespace(
        setLevel=lambda *a: None, info=lambda *a: None, error=lambda *a: None
    )
    module("aiofiles", open=FakeFile)
    module("fastapi", FastAPI=FakeFastAPI, File=lambda *a, **k: None, UploadFile=Upload)
    module("funasr", AutoModel=lambda **k: types.SimpleNamespace(generate=generate))
    module("modelscope")
    module("modelscope.utils")
    module("modelscope.utils.logger", get_logger=lambda **k: logger)
    module("uvicorn")
    monkeypatch.setitem(sys.modules, "ffmpeg", FakeFFmpeg(broken))
    monkeypatch.setattr(sys, "argv", ["server.py", "--temp_dir", str(temp_dir)])

    spec = importlib.util.spec_from_file_location("http_server_under_test", SERVER)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    return server


def _result(input, **kwargs):
    assert input == b"recording"
    return [{"text": "hello", "sentence_info": [{"text": "hello", "start": 0, "end": 1}]}]


def _failure(input, **kwargs):
    raise RuntimeError("model error")


def test_upload_is_deleted_after_a_transcription(monkeypatch, tmp_path):
    server = _load(monkeypatch, tmp_path, False, _result)
    response = asyncio.run(server.api_recognition(Upload()))
    assert response["text"] == "hello" and response["code"] == 0
    assert os.listdir(tmp_path) == []


def test_upload_is_deleted_when_it_cannot_be_decoded(monkeypatch, tmp_path):
    server = _load(monkeypatch, tmp_path, True, _result)
    assert asyncio.run(server.api_recognition(Upload()))["code"] == 1
    assert os.listdir(tmp_path) == []


def test_upload_is_deleted_when_the_model_fails(monkeypatch, tmp_path):
    server = _load(monkeypatch, tmp_path, False, _failure)
    with pytest.raises(RuntimeError, match="model error"):
        asyncio.run(server.api_recognition(Upload()))
    assert os.listdir(tmp_path) == []


def test_decoded_audio_is_passed_as_pcm(monkeypatch, tmp_path):
    # ffmpeg has already decoded the recording, and AutoModel takes very quiet PCM for MP3.
    formats = []

    def generate(input, **kwargs):
        formats.append(kwargs.get("input_format"))
        return _result(input)

    server = _load(monkeypatch, tmp_path, False, generate)
    asyncio.run(server.api_recognition(Upload()))
    assert formats == ["pcm_s16le"]
