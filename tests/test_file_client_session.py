"""File-mode CLI contracts over loopback, without a model or microphone."""

import asyncio
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import wave

import pytest
from websockets.legacy.server import serve


CLIENT = Path(__file__).resolve().parents[1] / "examples/industrial_data_pretraining/fun_asr_nano/client_python.py"


@pytest.fixture
def client():
    spec = importlib.util.spec_from_file_location("local_client", CLIENT)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    return client


def test_file_and_microphone_are_mutually_exclusive(client, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["client_python.py", "--file", "chosen.wav", "--mic"])

    def forbidden(coro):
        coro.close()
        pytest.fail("ambiguous input reached an input handler")

    monkeypatch.setattr(asyncio, "run", forbidden)
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 2


def test_interrupted_file_is_not_success(client, monkeypatch):
    def interrupt(coro):
        coro.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, "argv", ["client_python.py", "--file", "chosen.wav"])
    monkeypatch.setattr(asyncio, "run", interrupt)
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 130


@pytest.mark.parametrize("case,expected", [
    ("started", 1), ("hotwords_set", 1), ("not_json", 1),
    ("stopped", 1), ("closed", 1), ("early_final", 1), ("invalid_final", 1),
    ("silent_start", 1), ("silent_final", 1), ("complete", 0), ("empty_transcript", 0),
    ("closed_at_start", 1), ("string_flag", 1), ("partial_only", 1), ("silent_hotwords", 1),
])
def test_file_session(tmp_path, case, expected):
    pcm = b"\x01\x02" * 16000
    wav = tmp_path / "sample.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(pcm)
    events = []

    async def run():
        async def handler(ws, path=None):
            async for msg in ws:
                events.append(msg)
                if msg == "START":
                    if case == "closed_at_start":
                        await ws.close()
                        break
                    if case == "silent_start":
                        continue
                    if case == "not_json":
                        await ws.send("not an event")
                    else:
                        event = "stopped" if case == "started" else "started"
                        await ws.send(json.dumps({"event": event}))
                elif msg == "HOTWORDS:test":
                    if case == "silent_hotwords":
                        continue
                    event = "stopped" if case == "hotwords_set" else "hotwords_set"
                    await ws.send(json.dumps({"event": event}))
                elif isinstance(msg, bytes) and case == "early_final":
                    if sum(isinstance(e, bytes) for e in events) == 1:
                        await ws.send(json.dumps({"is_final": True, "sentences": []}))
                elif msg == "STOP":
                    if case == "silent_final":
                        continue
                    if case in ("string_flag", "partial_only"):
                        await ws.send(json.dumps({"is_final": "false" if case == "string_flag" else False,
                                                  "sentences": [{"text": "a partial result"}]}))
                    if case in ("complete", "empty_transcript", "invalid_final"):
                        reply = {"is_final": True}
                        if case != "invalid_final":
                            reply["sentences"] = [] if case == "empty_transcript" else [{"text": "local fixture"}]
                        await ws.send(json.dumps(reply))
                    if case != "closed":
                        await ws.send(json.dumps({"event": "stopped"}))
                    await ws.close()

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            args = [sys.executable, str(CLIENT), "--server", f"ws://127.0.0.1:{port}",
                    "--file", str(wav), "--hotwords", "test"]
            if case.startswith("silent_") or case == "empty_transcript":
                args.extend(["--response-timeout", "0.2"])
            proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE,
                                                        stderr=asyncio.subprocess.PIPE)
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return proc.returncode, stdout.decode(), stderr.decode()

    code, stdout, stderr = asyncio.run(run())
    assert code == expected, (stdout, stderr)
    if case in ("started", "not_json", "silent_start", "closed_at_start"):
        assert events == ["START"]
    elif case in ("hotwords_set", "silent_hotwords"):
        assert events == ["START", "HOTWORDS:test"]
    elif case == "early_final":
        assert "STOP" not in events
    else:
        assert events[0:2] == ["START", "HOTWORDS:test"] and events[-1] == "STOP"
        assert b"".join(e for e in events if isinstance(e, bytes)) == pcm
    if expected == 0:
        assert "Done." in stdout
    else:
        assert "Done." not in stdout and "File session" in stderr
    if case.startswith("silent_"):
        assert "timed out" in stderr
    if case == "partial_only":
        assert "Processing file..." in stdout and "Recording..." not in stdout


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_response_deadline_must_be_finite_and_positive(value):
    result = subprocess.run([sys.executable, str(CLIENT), "--file", "not-opened.wav",
                             "--response-timeout", value], capture_output=True, timeout=10)
    assert result.returncode == 2 and b"finite positive" in result.stderr


def test_empty_file_stops_before_connecting(tmp_path):
    path = tmp_path / "empty.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    result = subprocess.run([sys.executable, str(CLIENT), "--file", str(path)],
                            capture_output=True, timeout=10)
    assert result.returncode == 1 and b"no audio frames" in result.stderr
    assert b"Connecting" not in result.stdout
