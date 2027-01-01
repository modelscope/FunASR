import importlib.util
import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "server" / "funasr_gguf_server.py"


def load_server_module():
    spec = importlib.util.spec_from_file_location("funasr_gguf_server", SERVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["funasr_gguf_server"] = module
    spec.loader.exec_module(module)
    return module


def test_build_command_adds_model_audio_vad_backend_and_extra_args(tmp_path):
    server = load_server_module()
    cfg = server.ServerConfig(
        binary="/opt/funasr/llama-funasr-sensevoice",
        model="/models/sensevoice.gguf",
        vad="/models/fsmn-vad.gguf",
        backend="cuda",
        extra_args=["--keep-tags"],
        work_dir=str(tmp_path),
    )

    command = server.build_command(cfg, "/tmp/request.wav")

    assert command == [
        "/opt/funasr/llama-funasr-sensevoice",
        "-m",
        "/models/sensevoice.gguf",
        "-a",
        "/tmp/request.wav",
        "--vad",
        "/models/fsmn-vad.gguf",
        "--backend",
        "cuda",
        "--keep-tags",
    ]


def test_transcription_endpoint_runs_binary_and_returns_openai_json(tmp_path):
    server = load_server_module()
    fake_binary = tmp_path / "fake_funasr.py"
    captured_args = tmp_path / "args.json"
    fake_binary.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        f"pathlib.Path({str(captured_args)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        "print('hello from gguf')\n",
        encoding="utf-8",
    )
    fake_binary.chmod(0o755)

    cfg = server.ServerConfig(
        binary=str(fake_binary),
        model=str(tmp_path / "sensevoice.gguf"),
        vad=str(tmp_path / "fsmn-vad.gguf"),
        backend=None,
        extra_args=["--ids"],
        work_dir=str(tmp_path),
    )
    httpd = server.create_server("127.0.0.1", 0, cfg)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        boundary = "----funasr-test-boundary"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
            "RIFFfake-audio\r\n"
            f"--{boundary}--\r\n"
        ).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{httpd.server_port}/v1/audio/transcriptions",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))

        assert response.status == 200
        assert payload == {"text": "hello from gguf"}
        args = json.loads(captured_args.read_text(encoding="utf-8"))
        assert args[:4] == ["-m", str(tmp_path / "sensevoice.gguf"), "-a", args[3]]
        assert os.path.exists(args[3]) is False
        assert args[4:] == ["--vad", str(tmp_path / "fsmn-vad.gguf"), "--ids"]
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def gbk_locale(monkeypatch):
    real_run = subprocess.run

    def gbk_default_run(*args, **kwargs):
        # Simulate a Chinese Windows locale: text mode without an explicit encoding.
        if kwargs.get("text") and kwargs.get("encoding") is None:
            kwargs["encoding"] = "cp936"
        return real_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", gbk_default_run)


def transcribe_with_fake_engine(monkeypatch, stdout=b"", stderr=b"", exit_code=0):
    """Call transcribe_file with a Python script as the binary, so it also starts on Windows."""
    server = load_server_module()
    script = (
        "import sys\n"
        f"sys.stdout.buffer.write({stdout!r})\n"
        f"sys.stderr.buffer.write({stderr!r})\n"
        f"sys.exit({exit_code})\n"
    )
    # Keep Python startup hooks from adding unrelated bytes to the simulated engine stderr.
    monkeypatch.setattr(server, "build_command", lambda *_: [sys.executable, "-I", "-S", "-c", script])
    config = server.ServerConfig(binary="fake", model="fake.gguf")
    return server.transcribe_file(config, "request.wav")


def test_transcribe_file_reads_utf8_output_under_a_gbk_locale(monkeypatch, gbk_locale):
    transcript = "欢迎大家来体验达摩院推出的语音识别模型"

    text = transcribe_with_fake_engine(monkeypatch, stdout=f"{transcript}\n".encode("utf-8"))

    assert text == transcript


def test_transcribe_file_keeps_the_transcript_around_an_invalid_byte(monkeypatch):
    text = transcribe_with_fake_engine(monkeypatch, stdout="你好".encode("utf-8") + b"\xff ok\n")

    assert text == "你好\ufffd ok"


def test_transcribe_file_keeps_an_engine_error_that_is_not_utf8(monkeypatch):
    # On Windows, a path in an engine error is in the local code page.
    stderr = "cannot open 模型.gguf\n".encode("cp936")

    with pytest.raises(subprocess.CalledProcessError) as error:
        transcribe_with_fake_engine(monkeypatch, stderr=stderr, exit_code=1)

    assert error.value.stderr.startswith("cannot open ")


def test_server_options():
    server = load_server_module()
    parser = server.build_arg_parser()
    required = ["--binary", "engine", "--model", "weights.gguf"]
    assert parser.parse_args(required).model_id == "funasr-gguf"
    args = parser.parse_args(required + [
        "--model-id", "sensevoice", "--backend", "vulkan", "--extra-arg=--keep-tags",
    ])
    assert (args.model_id, args.backend, args.extra_arg) == ("sensevoice", "vulkan", ["--keep-tags"])


@pytest.fixture
def gguf_endpoint(tmp_path, monkeypatch):
    server = load_server_module()
    config = server.ServerConfig(binary="engine", model=str(tmp_path / "private.gguf"), work_dir=str(tmp_path))
    calls = []

    def transcribe(cfg, path):
        assert Path(path).read_bytes() == b"audio"
        calls.append(list(cfg.extra_args))
        return "1\n00:00:00,100 --> 00:00:01,750\n你好" if "--srt" in cfg.extra_args else "你好"

    monkeypatch.setattr(server, "transcribe_file", transcribe)
    httpd = server.create_server("127.0.0.1", 0, config)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{httpd.server_port}/v1", calls
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()
        assert not list(tmp_path.iterdir())


def upload(url, fmt):
    body = (
        '--test\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n\r\naudio\r\n'
        '--test\r\nContent-Disposition: form-data; name="model"\r\n\r\nlegacy-alias\r\n'
        f'--test\r\nContent-Disposition: form-data; name="response_format"\r\n\r\n{fmt}\r\n'
        '--test--\r\n'
    ).encode()
    request = urllib.request.Request(
        url + "/audio/transcriptions",
        data=body,
        headers={"Content-Type": "multipart/form-data; boundary=test"},
    )
    return urllib.request.urlopen(request, timeout=10)


def test_discovery_and_transcription_formats_are_per_request(gguf_endpoint):
    _, url, calls = gguf_endpoint
    with urllib.request.urlopen(url + "/models", timeout=10) as response:
        models = json.load(response)
    assert models["object"] == "list"
    assert [m["id"] for m in models["data"]] == ["funasr-gguf"]
    assert "private.gguf" not in str(models)
    with upload(url, "srt") as response:
        assert response.headers.get_content_type() == "application/x-subrip"
        assert response.read().decode() == "1\n00:00:00,100 --> 00:00:01,750\n你好\n\n"
    with upload(url, "text") as response:
        assert response.headers.get_content_type() == "text/plain"
        assert response.read().decode() == "你好"
    with upload(url, "json") as response:
        assert response.headers.get_content_type() == "application/json"
        assert json.load(response) == {"text": "你好"}
    assert calls == [["--srt"], [], []]


def test_format_errors_do_not_return_fake_subtitles(gguf_endpoint, monkeypatch):
    server, url, calls = gguf_endpoint
    with pytest.raises(urllib.error.HTTPError) as error:
        upload(url, "--keep-tags")
    assert error.value.code == 400
    assert error.value.headers.get_content_type() == "application/json"
    assert "response_format" in json.load(error.value)["error"]["message"]
    assert not calls

    def fail(*args):
        raise subprocess.CalledProcessError(1, "engine", stderr="read audio failed\n")

    monkeypatch.setattr(server, "transcribe_file", fail)
    with pytest.raises(urllib.error.HTTPError) as error:
        upload(url, "srt")
    assert error.value.code == 400
    assert error.value.headers.get_content_type() == "application/json"
    assert json.load(error.value)["error"]["message"]


def test_verbose_segments_come_from_one_native_call(gguf_endpoint, monkeypatch):
    server, url, _ = gguf_endpoint
    calls = []

    def subtitles(config, path):
        calls.append(config.extra_args)
        return (
            "1\r\n00:00:01,250 --> 00:00:05,500\r\n早上好\r\nGood morning\r\n\r\n"
            "2\r\n01:02:03,025 --> 01:02:04,000\r\n第二段"
        )

    monkeypatch.setattr(server, "transcribe_file", subtitles)
    with upload(url, "verbose_json") as response:
        assert response.headers.get_content_type() == "application/json"
        assert json.load(response) == {
            "text": "早上好\nGood morning\n第二段",
            "segments": [
                {"id": 0, "start": 1.25, "end": 5.5, "text": "早上好\nGood morning"},
                {"id": 1, "start": 3723.025, "end": 3724.0, "text": "第二段"},
            ],
        }
    assert calls == [["--srt"]]


def test_verbose_silence_and_next_plain_request(gguf_endpoint, monkeypatch):
    server, url, _ = gguf_endpoint

    def silence(config, path):
        return "" if "--srt" in config.extra_args else "下一段"

    monkeypatch.setattr(server, "transcribe_file", silence)
    with upload(url, "verbose_json") as response:
        assert json.load(response) == {"text": "", "segments": []}
    with upload(url, "json") as response:
        assert json.load(response) == {"text": "下一段"}


@pytest.mark.parametrize("invalid", [
    "untimed output",
    "1\n00:00:01,000 --> 00:00:00,500\na",
    "1\n00:00:00,000 --> 00:60:00,000\na",
    "1\n00:00:03,000 --> 00:00:04,000\na\n\n2\n00:00:01,000 --> 00:00:02,000\nb",
    "1\n00:00:00,000 --> 00:00:01,000\na\n\n2\ntruncated",
])
def test_invalid_native_subtitles_fail_as_a_unit(gguf_endpoint, monkeypatch, invalid):
    server, url, _ = gguf_endpoint
    monkeypatch.setattr(server, "transcribe_file", lambda *_: invalid)
    with pytest.raises(urllib.error.HTTPError) as error:
        upload(url, "verbose_json")
    assert error.value.code == 502
    assert json.load(error.value) == {"error": {"message": "invalid subtitle output from engine"}}
