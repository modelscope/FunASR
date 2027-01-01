"""The HTML5 page and other clients in runtime/ work with funasr_wss_server.py.

Only the clients in runtime/python offer the "binary" subprotocol. The Python server sends the
timestamps as an array, and the C++ server as a string.
"""

import asyncio
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVER_PATH = ROOT / "runtime/python/websocket/funasr_wss_server.py"
HTML5_PATH = ROOT / "runtime/html5/static/main.js"


@pytest.fixture
def server(monkeypatch):
    for name in ("websockets", "scipy", "torch"):
        pytest.importorskip(name)
    # The server builds its models with AutoModel when it is imported.
    fake_funasr = types.ModuleType("funasr")
    fake_funasr.AutoModel = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)
    argv = [str(SERVER_PATH), "--host", "127.0.0.1", "--port", "0", "--certfile", ""]
    monkeypatch.setattr(sys, "argv", argv)
    spec = importlib.util.spec_from_file_location("funasr_wss_server_html5", SERVER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    module.EXECUTOR.shutdown(wait=True)


def _negotiate(server, monkeypatch, serve, offers):
    """Start main() of the server and return the subprotocol of a client for each offer."""
    import websockets

    async def run():
        started = asyncio.get_running_loop().create_future()

        async def recording_serve(*args, **kwargs):
            started.set_result(await serve(*args, **kwargs))
            return started.result()

        monkeypatch.setattr(server.websockets, "serve", recording_serve, raising=False)
        main = asyncio.create_task(server.main())
        port = (await asyncio.wait_for(started, 10)).sockets[0].getsockname()[1]
        selected = []
        try:
            for offer in offers:
                async with websockets.connect(
                    f"ws://127.0.0.1:{port}", subprotocols=offer
                ) as websocket:
                    selected.append(websocket.subprotocol)
        finally:
            started.result().close()
            await asyncio.wait_for(main, 10)
        return selected

    return asyncio.run(run())


OFFERS = [["binary"], None, ["chat"], ["chat", "binary"]]
SELECTED = ["binary", None, None, "binary"]


def test_clients_without_the_subprotocol_are_accepted(server, monkeypatch):
    import websockets

    assert _negotiate(server, monkeypatch, websockets.serve, OFFERS) == SELECTED


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_older_websockets_server_selects_the_same(server, monkeypatch):
    # websockets.serve was this server before websockets 14.
    legacy = pytest.importorskip("websockets.legacy.server")
    assert _negotiate(server, monkeypatch, legacy.serve, OFFERS) == SELECTED


def _run_page_functions(script):
    """Run script in Node.js after the message handling functions of the HTML5 page."""
    source = HTML5_PATH.read_text(encoding="utf-8")
    functions = [
        re.search(rf"^function {name}\(.*?^}}", source, re.M | re.S).group()
        for name in ("handleWithTimestamp", "getJsonMessage", "stop")
    ]
    setup = """
        const print = console.log; console.log = () => {};
        let isfilemode = true, rec_text = "", offline_text = "", closed = 0;
        const area = {}, info_div = {}, btnStart = {}, btnStop = {}, btnConnect = {};
        const document = {getElementById: () => area};
        const wsconnecter = {wsStop: () => { closed += 1; }, wsSend: (data) => sent.push(data)};
        const sent = [], getAsrMode = () => "offline"; let sampleBuf = [], isRec;
        const play_file = () => {};
    """
    result = subprocess.run(
        ["node", "-e", setup + "\n".join(functions) + script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


@needs_node
@pytest.mark.parametrize("encode", [lambda timestamp: timestamp, json.dumps])
def test_html5_page_reads_timestamps_of_both_servers(encode):
    arguments = json.dumps(["你好，世界", encode([[270, 510], [510, 750], [770, 930], [930, 1170]])])
    text = _run_page_functions(f"print(JSON.stringify(handleWithTimestamp(...{arguments})));")
    assert text == "0.27:你好\n0.77:世界\n"


@needs_node
@pytest.mark.parametrize(
    "text, timestamps, expected",
    [
        ("it's a test", 3, "0:it's\n1:a\n2:test\n"),
        ("用python写，然后测试", 7, "0:用python写\n3:然后测试\n"),
        # inverse text normalization can leave more text than timestamps
        ("好，2026", 1, "0:好\n2026\n"),
    ],
)
def test_html5_page_counts_words_and_characters(text, timestamps, expected):
    arguments = json.dumps([text, [[1000 * i, 1000 * i + 500] for i in range(timestamps)]])
    result = _run_page_functions(f"print(JSON.stringify(handleWithTimestamp(...{arguments})));")
    assert result == expected


def _page_after_each_message(messages):
    return _run_page_functions(
        f"""
        const states = [];
        for (const message of {json.dumps(messages)}) {{
            getJsonMessage({{data: JSON.stringify(message)}});
            states.push([area.value, closed]);
        }}
        print(JSON.stringify(states));
        """
    )


@needs_node
def test_html5_page_waits_for_all_segments_of_the_python_server(server):
    server.model_asr = SimpleNamespace(generate=lambda input, **kwargs: [{"text": "one"}])
    server.get_speaker_db_cached = lambda *args, **kwargs: {}
    server.model_punc = None
    messages = []

    async def send(message):
        messages.append(json.loads(message))

    websocket = SimpleNamespace(
        mode="offline",
        wav_name="h5",
        status_dict_asr={},
        status_dict_punc={},
        model_audio_fs=16000,
        is_speaking=True,
        send=send,
    )
    asyncio.run(server.async_asr(websocket, b"\x01\x00" * 160))
    end = {"mode": "offline", "wav_name": "h5", "is_final": True, "is_end": True}
    states = _page_after_each_message([messages[0], messages[0], end])
    assert states == [["one", 0], ["oneone", 0], ["oneone", 1]]


@needs_node
def test_html5_page_closes_at_is_final_without_is_end():
    # as the C++ 2pass server sends it
    messages = [
        {"mode": "offline", "text": "one", "is_final": False},
        {"mode": "offline", "text": "two", "is_final": True},
    ]
    assert _page_after_each_message(messages) == [["one", 0], ["onetwo", 1]]


@needs_node
def test_html5_page_asks_for_the_end_message_and_closes_on_an_error():
    request = json.loads(_run_page_functions("stop(); print(JSON.stringify(sent[0]));"))
    assert request["is_speaking"] is False and request["is_end"] is True
    error = {"mode": "offline", "is_final": False, "is_end": True, "error": "failed"}
    assert _page_after_each_message([error]) == [["", 1]]


@needs_node
def test_html5_local_microphone_and_connection_lifecycle():
    script = r"""
        const assert = require("node:assert/strict");
        const fs = require("node:fs");
        const vm = require("node:vm");
        const source = fs.readFileSync("main.js", "utf8");
        const connector = fs.readFileSync("wsconnecter.js", "utf8");

        function load(url) {
            const el = {}, timers = new Map();
            const document = {
                getElementById: id => el[id] ??= {value: "", disabled: false},
                getElementsByName: () => [],
                querySelectorAll: () => [],
            };
            const mic = {
                open(ok, fail) { this.deny ? fail() : ok(); },
                start() { this.active = true; },
                stop(ok, fail, autoClose) { if (autoClose) this.close(); },
                close() { this.active = false; },
            };
            function Recorder() {
                assert.equal(Recorder.TrafficImgUrl, "");
                return mic;
            }
            function WebSocket(uri) {
                this.uri = uri;
                this.readyState = 1;
                this.send = data => { this.sent = JSON.parse(data); };
                this.close = () => { this.readyState = 3; this.onclose(); };
                this.receive = data => this.onmessage({data: JSON.stringify(data)});
                el.socket = this;
            }
            const window = {location: new URL(url), WebSocket};
            const context = vm.createContext({
                window, document, Recorder, WebSocket,
                setTimeout(fn, ms) { timers.set(fn, ms); return fn; },
                clearTimeout(fn) { timers.delete(fn); },
            });
            vm.runInContext(connector, context);
            vm.runInContext(source, context);
            return {el, mic, timers};
        }

        for (const [url, address] of [
            ["file:///folder/index.html", "ws://127.0.0.1:10095/"],
            ["http://127.0.0.1:8000/index.html?q=1#mic", "ws://127.0.0.1:10095/"],
            ["http://localhost/", "ws://localhost:10095/"],
            ["http://[::1]:8080/", "ws://[::1]:10095/"],
            ["https://example.org:1337/static/index.html", "wss://example.org:10095/"],
            ["https://example.org/asr/static/index.html?x=1", "wss://example.org:10095/asr/"],
        ]) {
            const {el} = load(url);
            assert.equal(el.wssip.value, address);
            assert.equal(el.wsslink.hidden, address.startsWith("ws:"));
        }

        const {el, mic, timers} = load("file:///folder/index.html");
        el.wssip.value = "ws://localhost:7777/speech";
        function start() {
            assert.equal(el.btnConnect.disabled, false);
            el.btnConnect.onclick();
            assert.equal(el.socket.uri, el.wssip.value);
            el.socket.onopen();
            el.btnStart.onclick();
        }
        mic.deny = true;
        start();
        assert.match(el.info_div.textContent, /权限/);
        mic.deny = false;
        start();
        assert.equal(mic.active, true);
        el.socket.close();
        assert.equal(mic.active, false);

        start();
        el.btnStop.onclick();
        assert.equal(mic.active, false);
        assert.equal(el.socket.sent.is_end, true);
        const [timeout] = timers.keys();
        assert.ok(timers.get(timeout) > 3000);
        el.socket.receive({mode:"2pass-offline", text:"one", is_final:true, is_end:false});
        assert.equal(el.socket.readyState, 1);
        el.socket.receive({mode:"2pass-offline", text:"two", is_final:true, is_end:true});
        assert.equal(el.varArea.value, "onetwo");
        assert.equal(timers.size, 0);
        start();
        timeout();
        assert.equal(el.socket.readyState, 1);
        el.btnStop.onclick();
        el.socket.receive({mode:"2pass-offline", text:"done", is_final:true});
        assert.equal(el.socket.readyState, 3);
    """
    result = subprocess.run(
        ["node", "-e", script], cwd=HTML5_PATH.parent, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
