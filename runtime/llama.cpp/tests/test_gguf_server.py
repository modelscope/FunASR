import importlib.util
import json
import os
import subprocess
import sys
import threading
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
    monkeypatch.setattr(server, "build_command", lambda *_: [sys.executable, "-c", script])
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
