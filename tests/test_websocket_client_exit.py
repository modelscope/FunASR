import asyncio
import json
import sys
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
