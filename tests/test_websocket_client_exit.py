import asyncio
import json
import sys
import wave
from pathlib import Path

import pytest
import websockets


CLIENT = Path(__file__).resolve().parents[1] / "runtime/python/websocket/funasr_wss_client.py"


@pytest.mark.parametrize(
    "mode,replies",
    [
        ("offline", ("ok",)),
        ("online", ("ok",)),
        ("2pass", ("ok",)),
        ("offline", ("reject",)),
        ("online", ("timeout",)),
        ("2pass", ("reject", "ok")),
    ],
)
def test_file_cli_exit_reflects_all_final_acknowledgements(tmp_path, mode, replies):
    pcm = tmp_path / "input.pcm"
    pcm.write_bytes(bytes(640))
    manifest = tmp_path / "files.scp"
    manifest.write_text("".join(f"{reply} {pcm}\n" for reply in replies), encoding="utf-8")
    received = {}

    async def peer(ws):
        first = json.loads(await ws.recv())
        data = bytearray()
        async for frame in ws:
            if isinstance(frame, bytes):
                data.extend(frame)
                continue
            if json.loads(frame).get("is_end"):
                key = first["wav_name"]
                received[key] = (first["mode"], bytes(data))
                if key != "timeout":
                    await ws.send(json.dumps({
                        "is_end": True, "is_final": key == "ok",
                        "error": "test rejection" if key == "reject" else "",
                    }))
                await ws.wait_closed()
                return

    async def run():
        async with websockets.serve(peer, "127.0.0.1", 0, subprotocols=["binary"]) as server:
            port = server.sockets[0].getsockname()[1]
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(CLIENT), "--host", "127.0.0.1", "--port", str(port),
                "--ssl", "0", "--audio_in", str(manifest), "--mode", mode,
                "--thread_num", str(len(replies)), "--result_timeout", "1",
                "--send_without_sleep", "--log_dir", str(tmp_path / "logs"),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=20)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return proc.returncode, stderr.decode()

    code, stderr = asyncio.run(run())
    assert received == {name: (mode, pcm.read_bytes()) for name in replies}
    if "reject" in replies:
        assert "test rejection" in stderr
    if "timeout" in replies:
        assert "did not acknowledge end of input" in stderr
    assert (code == 0) == all(name == "ok" for name in replies), stderr


@pytest.mark.parametrize("channels,width", [(1, 2), (2, 2), (1, 3)])
def test_wav_layout_checked_before_transmitting(tmp_path, channels, width):
    wav = tmp_path / "clip.wav"
    frames = bytes(range(120)) * channels * width
    with wave.open(str(wav), "wb") as out:
        out.setparams((channels, width, 8000, 0, "NONE", "not compressed"))
        out.writeframes(frames)

    controls = []
    audio = bytearray()

    async def peer(ws):
        async for msg in ws:
            if isinstance(msg, bytes):
                audio.extend(msg)
            else:
                control = json.loads(msg)
                controls.append(control)
                if control.get("is_end"):
                    await ws.send(json.dumps({"is_end": True, "is_final": True}))

    async def run():
        async with websockets.serve(peer, "127.0.0.1", 0, subprotocols=["binary"]) as server:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(CLIENT), "--host", "127.0.0.1",
                "--port", str(server.sockets[0].getsockname()[1]), "--ssl", "0",
                "--audio_in", str(wav), "--mode", "offline", "--result_timeout", "2",
                "--send_without_sleep", "--log_dir", str(tmp_path / "logs"),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=20)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return proc.returncode, stderr.decode()

    code, stderr = asyncio.run(run())
    if (channels, width) == (1, 2):
        assert code == 0, stderr
        assert controls[0]["audio_fs"] == 8000
        assert controls[0]["wav_format"] == "pcm"
        assert bytes(audio) == frames
    else:
        assert (code != 0, len(audio), len(controls)) == (True, 0, 0)
        assert "mono 16-bit PCM" in stderr


@pytest.mark.parametrize(
    "rate,chunk_interval,frame_bytes",
    [
        (11025, 10, 1322),  # 60 ms is 661.5 samples
        (22050, 20, 1322),  # 30 ms is 661.5 samples
        (8000, 10, 960),
        (16000, 10, 1920),
        (44100, 10, 5292),
    ],
)
def test_wav_frames_hold_whole_samples(tmp_path, rate, chunk_interval, frame_bytes):
    wav = tmp_path / "clip.wav"
    samples = bytes(range(200)) * (rate // 250)
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(samples)

    sent = []

    async def peer(ws):
        async for msg in ws:
            if isinstance(msg, bytes):
                sent.append(msg)
            elif json.loads(msg).get("is_end"):
                await ws.send(json.dumps({"is_end": True, "is_final": True}))

    async def run():
        async with websockets.serve(peer, "127.0.0.1", 0, subprotocols=["binary"]) as server:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(CLIENT), "--host", "127.0.0.1",
                "--port", str(server.sockets[0].getsockname()[1]), "--ssl", "0",
                "--audio_in", str(wav), "--mode", "offline", "--result_timeout", "2",
                "--chunk_interval", str(chunk_interval),
                "--send_without_sleep", "--log_dir", str(tmp_path / "logs"),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=20)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return proc.returncode, stderr.decode()

    code, stderr = asyncio.run(run())
    assert code == 0, stderr
    assert {len(frame) for frame in sent[:-1]} == {frame_bytes}
    assert b"".join(sent) == samples


@pytest.mark.parametrize(
    "mode,change,success",
    [
        ("cpp-offline", {}, True),
        ("cpp-offline", {"text": ""}, True),
        ("cpp-offline", {"wav_name": "other"}, False),
        ("cpp-offline", {"error": "decode failed"}, False),
        ("cpp-offline", {"text": None}, False),
        ("cpp-offline", {"is_final": True}, False),
        ("cpp-offline", {"is_end": True}, False),
        ("cpp-offline", {"mode": "2pass-offline"}, False),
        ("offline", {}, False),
    ],
)
def test_cpp_file_reply_is_opt_in(tmp_path, mode, change, success):
    pcm = tmp_path / "clip.pcm"
    pcm.write_bytes(bytes(640))
    received = []

    async def peer(ws):
        init = json.loads(await ws.recv())
        received.append(init["mode"])
        async for frame in ws:
            if isinstance(frame, bytes):
                received.append(frame)
            elif json.loads(frame).get("is_speaking") is False:
                result = {
                    "wav_name": init["wav_name"], "mode": "offline",
                    "text": "one reply", "is_final": False, **change,
                }
                await ws.send(json.dumps(result))
                # The C++ file server keeps the connection open without an end ACK.
                await ws.wait_closed()
                return

    async def run():
        async with websockets.serve(peer, "127.0.0.1", 0, subprotocols=["binary"]) as server:
            port = server.sockets[0].getsockname()[1]
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(CLIENT), "--host", "127.0.0.1", "--port", str(port),
                "--ssl", "0", "--audio_in", str(pcm), "--mode", mode,
                "--result_timeout", "1", "--send_without_sleep",
                "--log_dir", str(tmp_path / "logs"), "--output_dir", str(tmp_path / "out"),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=20)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return proc.returncode, stderr.decode()

    code, stderr = asyncio.run(run())
    assert received[0] == "offline" and b"".join(received[1:]) == pcm.read_bytes()
    assert (code == 0) == success, stderr
    output = (tmp_path / "out" / "text.0_0").read_text(encoding="utf-8")
    if success and not change:
        assert "one reply" in output
    if mode == "cpp-offline" and not success:
        assert not output


@pytest.mark.parametrize(
    "client_mode,final,success",
    [
        ("cpp-2pass", {"mode": "2pass-offline", "text": "correction"}, True),
        ("cpp-2pass", {"mode": "2pass-online", "text": "last chunk"}, True),
        ("cpp-2pass", {}, True),  # trailing silence, no mode in handle_result
        ("cpp-2pass", {"wav_name": "other", "text": "wrong"}, False),
        ("cpp-2pass", {"mode": "offline", "text": "wrong"}, False),
        ("cpp-2pass", {"error": "decode failed"}, False),
        ("cpp-2pass", {"text": "ERROR. Real-time transcription service ONLY SUPPORT PCM stream."}, False),
        ("cpp-2pass", {"text": "untyped text"}, False),
        ("cpp-2pass", {"text": None}, False),
        ("cpp-2pass", {"is_final": "true"}, False),
        ("cpp-2pass", {"is_final": False, "mode": "2pass-offline"}, False),
        ("cpp-2pass", {"is_end": True}, False),
        ("2pass", {"mode": "2pass-offline", "text": "segment"}, False),
    ],
)
def test_native_two_pass_file_completion(tmp_path, client_mode, final, success):
    pcm = tmp_path / "clip.pcm"
    pcm.write_bytes(bytes(640))
    received = []

    async def peer(ws):
        init = json.loads(await ws.recv())
        received.append(init["mode"])
        data = await ws.recv()
        received.append(data)
        meta = {"wav_name": init["wav_name"], "is_final": False}
        # An offline correction can arrive before the file is over.
        for mode, text in [("2pass-online", "partial"), ("2pass-offline", "sentence")]:
            await ws.send(json.dumps({**meta, "mode": mode, "text": text}))
        end = json.loads(await ws.recv())
        received.append(end["is_speaking"])
        await ws.send(json.dumps({**meta, "is_final": True, "text": "", **final}))
        await ws.wait_closed()

    async def run():
        async with websockets.serve(peer, "127.0.0.1", 0, subprotocols=["binary"]) as server:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, str(CLIENT), "--host", "127.0.0.1",
                "--port", str(server.sockets[0].getsockname()[1]), "--ssl", "0",
                "--audio_in", str(pcm), "--mode", client_mode, "--result_timeout", "1",
                "--log_dir", str(tmp_path / "logs"), "--output_dir", str(tmp_path / "out"),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=20)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            return proc.returncode, stderr.decode()

    code, stderr = asyncio.run(run())
    assert received == ["2pass", pcm.read_bytes(), False], stderr
    assert (code == 0) == success, stderr
    if success:
        events = tmp_path / "logs/meeting_0_0/events.jsonl"
        messages = [json.loads(s) for s in events.read_text(encoding="utf-8").splitlines()]
        assert [m["is_final"] for m in messages] == [False, False, True]
        assert [m["text"] for m in messages] == ["partial", "sentence", final.get("text", "")]


def test_two_pass_terminal_requires_a_matching_finished_input():
    # Check an early final reply directly, without relying on socket scheduling.
    import runpy
    from unittest.mock import patch

    with patch.object(sys, "argv", [str(CLIENT)]):
        request = runpy.run_path(str(CLIENT))["CppFileRequest"]("cpp-2pass")
    request.wav_name = "clip"
    message = {"mode": "2pass-offline", "text": "sentence", "wav_name": "clip"}
    assert not request.completes({**message, "is_final": False})
    with pytest.raises(RuntimeError):
        request.completes({**message, "is_final": True})
    request.input_ended = True
    with pytest.raises(RuntimeError):
        request.completes({**message, "wav_name": "different", "is_final": True})
    assert request.completes({**message, "is_final": True})
