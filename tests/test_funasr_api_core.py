import asyncio
import json
import ssl
import sys
import threading
from pathlib import Path

import pytest

websockets = pytest.importorskip("websockets")
pytest.importorskip("websocket")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime/funasr_api"))
from funasr_core import FunasrCore  # noqa: E402


def _serve(use_ssl):
    received = []
    got_config = threading.Event()
    state = {}

    async def peer(ws):
        async for msg in ws:
            received.append(msg)
            got_config.set()

    async def main():
        ssl_ctx = None
        if use_ssl:
            # Same self-signed certificate the runtime servers use by default.
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(
                ROOT / "runtime/ssl_key/server.crt", ROOT / "runtime/ssl_key/server.key"
            )
        async with websockets.serve(peer, "127.0.0.1", 0, ssl=ssl_ctx) as server:
            state["port"] = server.sockets[0].getsockname()[1]
            state["loop"] = asyncio.get_running_loop()
            state["stop"] = asyncio.Event()
            state["ready"].set()
            await state["stop"].wait()

    state["ready"] = threading.Event()
    thread = threading.Thread(target=asyncio.run, args=(main(),), daemon=True)
    thread.start()
    assert state["ready"].wait(10)
    return state, thread, received, got_config


@pytest.mark.parametrize("scheme", ["ws", "wss"])
def test_core_connects_and_sends_config(scheme):
    state, thread, received, got_config = _serve(use_ssl=scheme == "wss")
    try:
        core = FunasrCore(uri=f"{scheme}://127.0.0.1:{state['port']}/")
        core.new_connection()
        assert got_config.wait(5), "client never connected / sent its config"
        core.close()
    finally:
        state["loop"].call_soon_threadsafe(state["stop"].set)
        thread.join(10)

    config = json.loads(received[0])
    assert config["mode"] == "2pass"
    assert config["is_speaking"] is True
