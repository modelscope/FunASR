import asyncio
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

websockets = pytest.importorskip("websockets")
pytest.importorskip("websocket")

CLIENT_DIR = Path(__file__).resolve().parents[1] / "runtime/python/websocket"


def test_recognizer_import_without_numpy():
    code = """
import sys
sys.modules["numpy"] = None
from funasr_client_api import Funasr_websocket_recognizer
"""
    subprocess.run([sys.executable, "-c", code], cwd=CLIENT_DIR, check=True)


def test_recognizer_sends_session_config_on_connect():
    sys.path.insert(0, str(CLIENT_DIR))
    from funasr_client_api import Funasr_websocket_recognizer

    received = []
    ready = threading.Event()
    done = threading.Event()
    state = {}

    async def peer(ws):
        async for msg in ws:
            received.append(msg)
            if isinstance(msg, str) and json.loads(msg).get("is_speaking") is False:
                break
        done.set()

    async def main():
        async with websockets.serve(peer, "127.0.0.1", 0, subprotocols=["binary"]) as server:
            state["port"] = server.sockets[0].getsockname()[1]
            state["loop"] = asyncio.get_running_loop()
            state["stop"] = asyncio.Event()
            ready.set()
            await state["stop"].wait()

    thread = threading.Thread(target=asyncio.run, args=(main(),), daemon=True)
    thread.start()
    assert ready.wait(10)
    try:
        rcg = Funasr_websocket_recognizer(
            host="127.0.0.1", port=str(state["port"]), is_ssl=False,
            mode="2pass", chunk_size="5,10,5", wav_name="demo",
        )
        rcg.feed_chunk(bytes(640), wait_time=0.01)
        rcg.close(timeout=0)
        assert done.wait(10)
    finally:
        state["loop"].call_soon_threadsafe(state["stop"].set)
        thread.join(10)

    assert isinstance(received[0], str), received
    config = json.loads(received[0])
    assert config["mode"] == "2pass"
    assert config["chunk_size"] == [5, 10, 5]
    assert config["wav_name"] == "demo"
    assert config["is_speaking"] is True
    assert received[1] == bytes(640)
