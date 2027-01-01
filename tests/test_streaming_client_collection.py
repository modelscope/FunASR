"""Exercise the manual client CLI without a speech model or external service."""

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
from types import SimpleNamespace
import wave

import numpy as np
import pytest
from websockets.legacy.server import serve


ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "examples/industrial_data_pretraining/fun_asr_nano/client_test.py"
PYTHON_CLIENT = CLIENT.with_name("client_python.py")


@pytest.mark.parametrize("import_mode", ["prepend", "append", "importlib"])
def test_manual_client_does_not_request_pytest_fixtures(tmp_path, import_mode):
    client = tmp_path / "client_test.py"
    shutil.copyfile(CLIENT, client)
    sentinel = tmp_path / "test_sentinel.py"
    sentinel.write_text("def test_sentinel():\n    pass\n", encoding="utf-8")
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q",
         "--import-mode=" + import_mode, str(client), str(sentinel)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 test collected" in result.stdout, result.stdout
    assert "test_sentinel.py::test_sentinel" in result.stdout


def test_manual_client_help_preserves_cli_arguments():
    result = subprocess.run(
        [sys.executable, str(CLIENT), "--help"], cwd=CLIENT.parent,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for option in ("--server", "--file", "--hotwords"):
        assert option in result.stdout


@pytest.mark.parametrize("hotwords", ["", "hello,world"])
@pytest.mark.parametrize("missing_final,failed_session", [
    (False, None), (True, None), (False, 1), (False, 2), (False, 4),
])
def test_manual_client_checks_real_loopback_protocol(tmp_path, hotwords, missing_final, failed_session):
    audio_path = tmp_path / "short.wav"
    pcm = struct.pack("<1600h", *(i % 300 for i in range(1600)))
    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(pcm)

    async def run():
        sessions = []
        received_hotwords = []

        async def handler(ws, path=None):
            chunks = []
            async for message in ws:
                if message == "START":
                    chunks = []
                    await ws.send(json.dumps({"event": "started"}))
                elif isinstance(message, bytes):
                    chunks.append(message)
                elif message.startswith("HOTWORDS:"):
                    received_hotwords.append(message[9:])
                    await ws.send(json.dumps({"event": "hotwords_set", "hotwords": hotwords.split(",")}))
                elif message == "STOP":
                    sessions.append(b"".join(chunks))
                    if not missing_final:
                        reply = {"is_final": True, "sentences": [
                            {"text": "local protocol", "start": 0, "end": 100},
                        ]}
                        if len(sessions) == failed_session:
                            reply["failed_segments"] = [
                                {"start_ms": 0, "end_ms": 50, "used_partial": True}
                            ]
                        await ws.send(json.dumps(reply))
                    await ws.send(json.dumps({"event": "stopped"}))
                else:
                    raise AssertionError("Unexpected client command: " + message)

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            command = [sys.executable, str(CLIENT), "--server", f"ws://127.0.0.1:{port}",
                       "--file", str(audio_path), "--hotwords", hotwords]
            process = await asyncio.create_subprocess_exec(
                *command, cwd=CLIENT.parent,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=20)
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
        return process.returncode, stdout.decode(), stderr.decode(), sessions, received_hotwords

    code, output, errors, sessions, received_hotwords = asyncio.run(run())
    failures = 3 if missing_final else int(failed_session is not None)
    assert code == int(failures > 0), output + errors
    assert f"RESULTS: {3 - failures} passed, {failures} failed" in output
    if failed_session == 4:
        assert "Session 1 completed" in output and "Session 2 completed" not in output
    assert sessions == ([pcm, b"\0" * 1600, pcm] if missing_final else [pcm, b"\0" * 1600, pcm, pcm])
    assert received_hotwords == ([hotwords] if hotwords else [])


@pytest.mark.parametrize("client", [CLIENT, PYTHON_CLIENT], ids=lambda path: path.name)
@pytest.mark.parametrize("sample_rate", [8000, 16000, 44100, 48000])
def test_clients_send_one_channel_of_stereo_audio_at_16khz(tmp_path, client, sample_rate):
    audio_path = tmp_path / "stereo.wav"
    time = np.arange(sample_rate) / sample_rate
    left = np.sin(2 * np.pi * 440 * time) * 12000
    right = np.sin(2 * np.pi * 880 * time) * 24000
    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(np.column_stack([left, right]).astype("<i2").tobytes())

    async def run():
        sessions = []

        async def handler(ws, path=None):
            chunks = []
            async for message in ws:
                if message == "START":
                    chunks = []
                    await ws.send(json.dumps({"event": "started"}))
                elif isinstance(message, bytes):
                    chunks.append(message)
                elif message == "STOP":
                    sessions.append(b"".join(chunks))
                    await ws.send(json.dumps({"is_final": True, "sentences": [
                        {"text": "local protocol", "start": 0, "end": 1000},
                    ]}))
                    await ws.send(json.dumps({"event": "stopped"}))

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            process = await asyncio.create_subprocess_exec(
                sys.executable, str(client), "--server", f"ws://127.0.0.1:{port}",
                "--file", str(audio_path), cwd=client.parent,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=60)
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
        return process.returncode, stdout.decode(), stderr.decode(), sessions

    code, output, errors, sessions = asyncio.run(run())
    assert code == 0, output + errors
    sent = np.frombuffer(sessions[0], dtype="<i2")
    assert len(sent) == 16000
    assert np.abs(np.fft.rfft(sent)).argmax() == 440
    assert abs(int(np.abs(sent[4000:12000]).max()) - 12000) < 200


@pytest.mark.skipif(os.name != "posix", reason="sends SIGINT to the client subprocess")
@pytest.mark.parametrize("case", [
    "complete", "empty", "stopped", "timeout", "disconnected", "early_final", "bad_hotwords",
])
def test_microphone_session(tmp_path, case):
    # Shadow sounddevice in the child. No audio device or PortAudio is needed.
    (tmp_path / "sounddevice.py").write_text("""
import threading
import numpy as np

class InputStream:
    def __init__(self, **options):
        assert options["channels"] == 1 and options["samplerate"] == 16000
        assert options["blocksize"] == 1600 and options["dtype"] == "int16"
        self.callback = options["callback"]

    def __enter__(self):
        def produce():
            data = np.zeros((1600, 1), dtype=np.int16)
            for value in (1, 2):
                data.fill(value)
                self.callback(data, len(data), None, None)
            data.fill(0)

        worker = threading.Thread(target=produce)
        worker.start()
        worker.join()
        return self

    def __exit__(self, *args):
        print("input closed")
""", encoding="utf-8")
    messages = []

    async def run():
        async def handler(ws, path=None):
            async for msg in ws:
                messages.append(msg)
                if msg == "START":
                    await ws.send('{"event":"started"}')
                elif msg == "HOTWORDS:test":
                    if case == "bad_hotwords":
                        await ws.send('{"event":"stopped"}')
                        return
                    await ws.send('{"event":"hotwords_set"}')
                elif isinstance(msg, bytes) and len(messages) == 4:
                    if case == "disconnected":
                        return
                    if case == "early_final":
                        await ws.send('{"is_final":true,"sentences":[]}')
                        return
                    await ws.send('{"is_final":false,"sentences":[],"partial":"interim"}')
                    process.send_signal(signal.SIGINT)
                elif msg == "STOP":
                    if case == "timeout":
                        continue
                    if case in ("complete", "empty"):
                        result = [] if case == "empty" else [{"text": "last word", "spk": 1}]
                        await ws.send(json.dumps({"is_final": True, "sentences": result}))
                    await ws.send('{"event":"stopped"}')

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            process = await asyncio.create_subprocess_exec(
                sys.executable, str(PYTHON_CLIENT), "--server", f"ws://127.0.0.1:{port}",
                "--mic", "--no-spk", "--hotwords", "test", "--response-timeout", "0.5",
                env=dict(os.environ, PYTHONPATH=str(tmp_path), PYTHONASYNCIODEBUG="1"),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, err = await asyncio.wait_for(process.communicate(), timeout=10)
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
            return process.returncode, out.decode(), err.decode()

    code, output, errors = asyncio.run(run())
    success = case in ("complete", "empty")
    assert code == (0 if success else 1), (output, errors)
    assert "Traceback" not in errors and "never retrieved" not in errors, errors
    assert messages[:2] == ["START", "HOTWORDS:test"]
    if case == "bad_hotwords":
        assert len(messages) == 2 and "input closed" not in output
    else:
        assert output.count("input closed") == 1
        assert messages[2:4] == [np.full(1600, n, dtype=np.int16).tobytes() for n in (1, 2)]
        assert messages[4:] == ([] if case in ("disconnected", "early_final") else ["STOP"])
    if success:
        assert output.count("Done.") == 1 and "interim" in output
        assert ("last word" if case == "complete" else "0 sentences") in output
        assert "SPK1" not in output
    else:
        assert "Done." not in output and "Microphone session failed" in errors
    if case == "timeout":
        assert "timed out" in errors


def test_microphone_closes_before_a_blocked_send_finishes(monkeypatch):
    spec = importlib.util.spec_from_file_location("mic_client", PYTHON_CLIENT)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    handlers = [signal.default_int_handler]
    chunks = []

    def install(sig, handler):
        assert sig == signal.SIGINT
        handlers.append(handler)
        return handlers[-2]

    async def run():
        closed = asyncio.Event()

        class Stream:
            def __init__(self, **options):
                self.callback = options["callback"]

            def __enter__(self):
                self.callback(np.array([1], dtype=np.int16), 1, None, None)
                return self

            def __exit__(self, *args):
                # The last callback was submitted as the stream stopped.
                self.callback(np.array([2], dtype=np.int16), 1, None, None)
                closed.set()

        async def send(chunk):
            chunks.append(chunk)
            if len(chunks) == 1:
                handlers[-1](signal.SIGINT, None)
                await asyncio.wait_for(closed.wait(), timeout=1)

        async def session(args, send_chunks, *, recording):
            await send_chunks(SimpleNamespace(send=send))

        monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(InputStream=Stream))
        monkeypatch.setattr(client, "signal", SimpleNamespace(SIGINT=signal.SIGINT, signal=install))
        monkeypatch.setattr(client, "stream_session", session)
        await asyncio.wait_for(client.run_mic(None), timeout=3)

    asyncio.run(run())
    assert handlers[-1] is handlers[0]
    assert b"".join(chunks) == np.array([1, 2], dtype=np.int16).tobytes()
