"""File-mode CLI contracts over loopback, without a model or microphone."""

import asyncio
import importlib.util
import json
from pathlib import Path
import struct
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
    ("failed_without_export", 1), ("closed_at_start", 1), ("string_flag", 1), ("partial_only", 1), ("silent_hotwords", 1),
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
                    if case == "failed_without_export":
                        await ws.send(json.dumps({"is_final": True, "duration_ms": 1000, "sentences": [],
                            "failed_segments": [{"start_ms": 25, "end_ms": 960, "used_partial": False}]}))
                    elif case in ("complete", "empty_transcript", "invalid_final"):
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
    if case == "failed_without_export":
        assert "25-960 ms" in stderr and "no transcript" in stderr and "retry" in stderr.lower()
    if case.startswith("silent_"):
        assert "timed out" in stderr
    if case == "partial_only":
        assert "Processing file..." in stdout and "Recording..." not in stdout


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_response_deadline_must_be_finite_and_positive(value):
    result = subprocess.run([sys.executable, str(CLIENT), "--file", "not-opened.wav",
                             "--response-timeout", value], capture_output=True, timeout=10)
    assert result.returncode == 2 and b"finite positive" in result.stderr


@pytest.mark.parametrize("flags,expected", [
    ([], (0, -1000, 32767, -32768)),
    (["--channel", "1"], (0, -1000, 32767, -32768)),
    (["--channel", "2"], (3111, 2001, 32767, -32768)),
    (["--channel", "mix"], (1556, 501, 32767, -32768)),
])
def test_stereo_file_sends_selected_pcm(tmp_path, flags, expected):
    audio = tmp_path / "call.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((2, 2, 16000, 0, "NONE", ""))
        f.writeframes(struct.pack("<8h", 0, 3111, -1000, 2001, 32767, 32767, -32768, -32768) * 400)
    chunks = []

    async def run():
        async def handler(ws, path=None):
            async for msg in ws:
                if isinstance(msg, bytes):
                    chunks.append(msg)
                elif msg == "START":
                    await ws.send('{"event":"started"}')
                elif msg == "STOP":
                    await ws.send('{"is_final":true,"sentences":[]}')
                    return

        async with serve(handler, "127.0.0.1", 0) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(CLIENT), "--server", url, "--file", str(audio),
                "--response-timeout", "2", *flags,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), 10)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            assert proc.returncode == 0, (stdout, stderr)

    asyncio.run(run())
    assert b"".join(chunks) == struct.pack("<4h", *expected) * 400


@pytest.mark.parametrize("channels,selection", [(1, "2"), (1, "mix"), (3, "mix")])
def test_unavailable_channel_stops_before_network(tmp_path, channels, selection):
    audio = tmp_path / "invalid.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((channels, 2, 16000, 0, "NONE", ""))
        f.writeframes(b"\x01\x00" * channels * 1600)
    result = subprocess.run([sys.executable, str(CLIENT), "--file", str(audio),
                             "--channel", selection], capture_output=True, timeout=10)
    assert result.returncode == 1 and b"channel" in result.stderr
    assert b"Connecting" not in result.stdout


def test_channel_option_requires_a_file(client, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["client_python.py", "--mic", "--channel", "2"])

    def forbidden(coro):
        coro.close()
        pytest.fail("a file channel must never start the microphone")

    monkeypatch.setattr(asyncio, "run", forbidden)
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 2
    assert "--file" in capsys.readouterr().err.splitlines()[-1]


def test_empty_file_stops_before_connecting(tmp_path):
    path = tmp_path / "empty.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    result = subprocess.run([sys.executable, str(CLIENT), "--file", str(path)],
                            capture_output=True, timeout=10)
    assert result.returncode == 1 and b"no audio frames" in result.stderr
    assert b"Connecting" not in result.stdout


@pytest.mark.parametrize("suffix,flags", [
    (".json", []), (".JSON", ["--no-spk"]), (".srt", []), (".vtt", []),
])
@pytest.mark.parametrize("case", ["final", "empty", "invalid", "stopped", "fallback"])
def test_export_only_after_stop(tmp_path, suffix, flags, case):
    out = tmp_path / ("字幕 A" + suffix)
    audio = tmp_path / "short.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(b"\x01\x00" * 3200)
    observed = []

    async def run():
        async def handler(ws, path=None):
            async for message in ws:
                observed.append((message, out.exists()))
                if message == "START":
                    await ws.send('{"event":"started"}')
                elif message == "STOP":
                    if case == "stopped":
                        await ws.send('{"event":"stopped"}')
                        return
                    rows = [{"start": 5, "end": 120, "spk": 0, "text": "你好\n\n世界"},
                            {"start_ms": 115, "end_ms": 200, "text": "A & B"}]
                    if case == "invalid":
                        rows[-1]["end_ms"] = 201
                    reply = {"is_final": True, "duration_ms": 200,
                             "sentences": [] if case == "empty" else rows}
                    if case == "fallback":
                        reply["failed_segments"] = [{"start_ms": 115, "end_ms": 200, "used_partial": True}]
                    await ws.send(json.dumps(reply))
                else:
                    await ws.send(json.dumps({"is_final": False, "partial": "DRAFT",
                                              "sentences": [{"text": "provisional"}]}))

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(CLIENT), "--server", f"ws://127.0.0.1:{port}",
                "--file", str(audio), "--output", str(out), *flags,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), 10)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return proc.returncode, stdout.decode(), stderr.decode()

    code, stdout, stderr = asyncio.run(run())
    assert code == (0 if case in ("final", "empty") else 1), stderr
    assert observed[0][0] == "START" and observed[-1][0] == "STOP"
    assert not any(exists for _, exists in observed)
    assert "DRAFT" in stdout and "Traceback" not in stderr
    assert ("Done." in stdout) == (code == 0)
    if case == "fallback":
        assert "你好" in stdout and "A & B" in stdout
        assert "115-200 ms" in stderr and "preview" in stderr
    if code:
        assert not out.exists() and list(tmp_path.iterdir()) == [audio]
        return
    text = out.read_text(encoding="utf-8")
    assert "DRAFT" not in text and "provisional" not in text and "\x1b" not in text
    if suffix.lower() == ".json":
        first = {"start": 5, "end": 120, "text": "你好\n\n世界"}
        if not flags:
            first["spk"] = 0
        expected = [first, {"start": 115, "end": 200, "text": "A & B"}]
        assert json.loads(text) == {"sentence_info": [] if case == "empty" else expected}
    elif suffix == ".srt":
        assert text == ("" if case == "empty" else
                        "1\n00:00:00,005 --> 00:00:00,120\n你好 世界\n\n"
                        "2\n00:00:00,115 --> 00:00:00,200\nA & B\n\n")
    else:
        assert text == ("WEBVTT\n\n" if case == "empty" else
                        "WEBVTT\n\n00:00:00.005 --> 00:00:00.120\n你好 世界\n\n"
                        "00:00:00.115 --> 00:00:00.200\nA &amp; B\n\n")


@pytest.mark.parametrize("path", ["old.json", "unsupported.txt", "missing/track.vtt"])
def test_bad_output_stops_before_input_or_upload(tmp_path, path):
    old = tmp_path / "old.json"
    old.write_bytes(b"keep")
    result = subprocess.run([sys.executable, str(CLIENT), "--file", "not-opened.wav",
                             "--output", str(tmp_path / path)], capture_output=True, timeout=10)
    assert result.returncode == 2 and b"unrecognized arguments" not in result.stderr
    assert b"Connecting" not in result.stdout and b"Traceback" not in result.stderr
    assert old.read_bytes() == b"keep"


def test_export_race_and_time_format(client, tmp_path):
    path = tmp_path / "lecture.srt"
    data = {"is_final": True, "duration_ms": 3600500,
            "sentences": [{"start": 3599999, "end": 3600500, "text": "new"}]}
    client.save_final(path, data, True)
    before = path.read_bytes()
    assert before == b"1\n00:59:59,999 --> 01:00:00,500\nnew\n\n"
    data["sentences"][0]["text"] = "replacement"
    with pytest.raises(client.SessionError):
        client.save_final(path, data, True)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("bad", [
    {"start": True}, {"start": -1}, {"start": 10}, {"end": 0}, {"end": "9"},
    {"end": 10.0}, {"end": 11}, {"start_ms": 1}, {"text": None}, {"text": " "},
    {"text": "bad\x00cue"}, {"spk": "0"}, {"spk": False},
])
def test_malformed_export_never_publishes(client, tmp_path, bad):
    row = {"start": 0, "end": 10, "text": "valid"}
    data = {"is_final": True, "duration_ms": 10, "sentences": [row, dict(row, **bad)]}
    with pytest.raises(client.SessionError):
        client.save_final(tmp_path / "output.vtt", data, True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failures", [None, {}, [{"start_ms": 0, "end_ms": 99, "used_partial": False}]])
def test_export_rejects_failed_segments(client, tmp_path, failures):
    output = tmp_path / "incomplete.srt"
    with pytest.raises(client.SessionError):
        client.save_final(output, {"duration_ms": 100, "is_final": True,
                                   "sentences": [], "failed_segments": failures}, True)
    assert not output.exists()


def test_export_rejects_nonfinal_and_decreasing_cues(client, tmp_path):
    out = tmp_path / "output.vtt"
    row = {"start": 1, "end": 10, "text": "<b> & -->"}
    result = {"is_final": True, "duration_ms": 10, "sentences": [row]}
    for bad in [dict(result, is_final=1), dict(result, sentences=[row, dict(row, start=0)]),
                dict(result, duration_ms=True), dict(result, sentences=[None])]:
        with pytest.raises(client.SessionError):
            client.save_final(out, bad, True)
        assert not out.exists()
    client.save_final(out, result, True)
    assert "&lt;b&gt; &amp; --&gt;" in out.read_text(encoding="utf-8")
