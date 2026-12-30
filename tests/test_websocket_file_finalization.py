import array
import ast
import asyncio
import json
import runpy
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SERVER_PATH = ROOT / "runtime/python/websocket/funasr_wss_server.py"
CLIENT_PATH = ROOT / "runtime/python/websocket/funasr_wss_client.py"
README_PATH = ROOT / "runtime/python/websocket/README.md"


def _load_async_function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == name
    )
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[name]


class FakeConnectionClosed(Exception):
    pass


class FakeInvalidState(Exception):
    pass


class FakeWebSocket:
    def __init__(self, incoming=()):
        self.incoming = iter(incoming)
        self.sent = []
        self.closed = False
        self.path = None

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.incoming)
        except StopIteration:
            raise StopAsyncIteration

    async def send(self, message):
        self.sent.append(message)

    async def close(self):
        self.closed = True


def _server_namespace(
    asr_calls,
    online_calls,
    vad_results=None,
    asr_error=None,
    online_error=None,
    asr_error_once=None,
    online_error_once=None,
    online_cache_states=None,
    reset_calls=None,
    vad_calls=None,
):
    vad_results = iter(vad_results or [])
    online_cache_states = online_cache_states if online_cache_states is not None else []
    reset_calls = reset_calls if reset_calls is not None else []
    vad_calls = vad_calls if vad_calls is not None else []

    async def async_vad(websocket, pcm):
        vad_calls.append(pcm)
        speech_start, speech_end = next(vad_results, (0, -1))
        boundaries = []
        if speech_start != -1:
            boundaries.append(("start", speech_start))
        if speech_end != -1:
            boundaries.append(("end", speech_end))
        return boundaries

    async def async_asr(websocket, audio):
        asr_calls.append(audio)
        if asr_error is not None:
            raise asr_error
        if asr_error_once is not None and len(asr_calls) == 1:
            raise asr_error_once
        await websocket.send(
            json.dumps(
                {
                    "mode": (
                        "2pass-offline" if websocket.mode == "2pass" else websocket.mode
                    ),
                    "text": "offline final",
                    "wav_name": websocket.wav_name,
                    "is_final": True,
                }
            )
        )

    async def async_asr_online(websocket, audio):
        online_calls.append(audio)
        online_cache_states.append(dict(websocket.status_dict_asr_online["cache"]))
        if online_error is not None:
            raise online_error
        if online_error_once is not None and len(online_calls) == 1:
            raise online_error_once
        if not websocket.status_dict_asr_online.get("is_final", False):
            websocket.status_dict_asr_online["cache"]["partial"] = True
        await websocket.send(
            json.dumps(
                {
                    "mode": (
                        "2pass-online" if websocket.mode == "2pass" else websocket.mode
                    ),
                    "text": "online final",
                    "wav_name": websocket.wav_name,
                    "is_final": True,
                }
            )
        )

    async def ws_reset(websocket):
        reset_calls.append(websocket)
        await websocket.close()

    return {
        "asyncio": asyncio,
        "json": json,
        "websockets": SimpleNamespace(
            ConnectionClosed=FakeConnectionClosed,
            InvalidState=FakeInvalidState,
        ),
        "websocket_users": set(),
        "args": SimpleNamespace(
            save_offline_segments=False, save_offline_segments_dir="unused"
        ),
        "_safe_int": lambda value, default: (
            int(value) if value is not None else default
        ),
        "_model_audio_fs": lambda audio_fs: audio_fs,
        "_pcm_duration_ms": lambda pcm, fs, ch, sampwidth: 10,
        "async_vad": async_vad,
        "model_vad": None,
        "async_asr": async_asr,
        "async_asr_online": async_asr_online,
        "run_blocking": None,
        "save_offline_wav_segment_sync": None,
        "SEM_WAV": None,
        "ws_reset": ws_reset,
    }


def _run_server(
    mode,
    frame_count=1,
    chunk_interval=10,
    chunk_size_value=(5, 10, 5),
    send_end_ack=True,
    vad_results=None,
    asr_error=None,
    online_error=None,
    asr_error_once=None,
    online_error_once=None,
    online_cache_states=None,
    vad_calls=None,
):
    audio = b"\x01\x00" * 160
    config = {
        "mode": mode,
        "chunk_interval": chunk_interval,
        "audio_fs": 16000,
        "wav_name": "sample",
        "is_speaking": True,
    }
    if chunk_size_value is not None:
        config["chunk_size"] = list(chunk_size_value)
    end_message = {"is_speaking": False}
    if send_end_ack:
        end_message["is_end"] = True
    incoming = [
        json.dumps(config),
        *([audio] * frame_count),
        json.dumps(end_message),
    ]
    websocket = FakeWebSocket(incoming)
    asr_calls = []
    online_calls = []
    namespace = _server_namespace(
        asr_calls,
        online_calls,
        vad_results=vad_results,
        asr_error=asr_error,
        online_error=online_error,
        asr_error_once=asr_error_once,
        online_error_once=online_error_once,
        online_cache_states=online_cache_states,
        vad_calls=vad_calls,
    )
    ws_serve = _load_async_function(SERVER_PATH, "ws_serve", namespace)
    asyncio.run(ws_serve(websocket))
    sent = [json.loads(message) for message in websocket.sent]
    return audio, asr_calls, online_calls, sent


def test_offline_end_control_flushes_buffer_before_acknowledgement():
    audio, asr_calls, online_calls, sent = _run_server("offline")

    assert asr_calls == [audio]
    assert online_calls == []
    assert sent[-1] == {
        "mode": "offline",
        "wav_name": "sample",
        "is_final": True,
        "is_end": True,
    }


def test_online_end_control_flushes_residual_frames_before_acknowledgement():
    audio, asr_calls, online_calls, sent = _run_server("online")

    assert asr_calls == []
    assert online_calls == [audio]
    assert sent[-1] == {
        "mode": "online",
        "wav_name": "sample",
        "is_final": True,
        "is_end": True,
    }


def test_2pass_end_control_flushes_online_and_offline_before_acknowledgement():
    audio, asr_calls, online_calls, sent = _run_server("2pass")

    assert online_calls == [audio]
    assert asr_calls == [audio]
    assert sent[-1] == {
        "mode": "2pass",
        "wav_name": "sample",
        "is_final": True,
        "is_end": True,
    }


def test_online_finalizes_cache_after_exact_chunk_boundary():
    audio, asr_calls, online_calls, sent = _run_server(
        "online", frame_count=2, chunk_interval=2
    )

    assert asr_calls == []
    assert online_calls == [audio * 2, b""]
    assert sent[-1]["is_end"] is True


def test_online_vad_endpoint_flushes_residual_audio_before_cache_reset():
    audio, asr_calls, online_calls, sent = _run_server("online", vad_results=[(0, 10)])

    assert asr_calls == []
    assert online_calls == [audio]
    assert sent[-1]["is_end"] is True


def test_online_vad_endpoint_flushes_exact_chunk_cache_before_reset():
    cache_states = []
    audio, asr_calls, online_calls, sent = _run_server(
        "online",
        chunk_interval=1,
        vad_results=[(0, 10)],
        online_cache_states=cache_states,
    )

    assert asr_calls == []
    assert online_calls == [audio, b""]
    assert cache_states == [{}, {"partial": True}]
    assert sent[-1]["is_end"] is True


def test_offline_end_uses_buffered_audio_when_vad_has_not_started():
    audio, asr_calls, online_calls, sent = _run_server(
        "offline", vad_results=[(-1, -1)]
    )

    assert online_calls == []
    assert asr_calls == [audio]
    assert sent[-1]["is_end"] is True


def test_offline_end_does_not_emit_empty_final_after_vad_completion():
    audio, asr_calls, online_calls, sent = _run_server("offline", vad_results=[(0, 10)])

    assert online_calls == []
    assert asr_calls == [audio]
    assert sent[-1]["is_end"] is True


def test_offline_end_flushes_tail_after_an_earlier_vad_completion():
    audio, asr_calls, online_calls, sent = _run_server(
        "offline", frame_count=2, vad_results=[(0, 10), (-1, -1)]
    )

    assert online_calls == []
    assert asr_calls == [audio, audio]
    assert sent[-1]["is_end"] is True


def test_offline_end_falls_back_when_vad_reports_only_an_endpoint():
    audio, asr_calls, online_calls, sent = _run_server(
        "offline", vad_results=[(-1, 10)]
    )

    assert online_calls == []
    assert asr_calls == [audio]
    assert sent[-1]["is_end"] is True


def test_offline_endpoint_only_audio_is_not_dropped_by_a_later_segment():
    audio, asr_calls, online_calls, sent = _run_server(
        "offline",
        frame_count=3,
        vad_results=[(-1, 10), (10, -1), (-1, 30)],
    )

    assert online_calls == []
    assert asr_calls == [audio, audio * 2]
    assert sent[-1]["is_end"] is True


def test_end_ack_reports_audio_discarded_without_chunk_size():
    _, asr_calls, online_calls, sent = _run_server("offline", chunk_size_value=None)

    assert asr_calls == []
    assert online_calls == []
    assert sent[-1]["is_end"] is True
    assert sent[-1]["is_final"] is False
    assert "chunk_size" in sent[-1]["error"]


def test_end_ack_reports_audio_discarded_for_invalid_vad_chunk_size():
    _, asr_calls, online_calls, sent = _run_server("offline", chunk_size_value=(5,))

    assert asr_calls == []
    assert online_calls == []
    assert sent[-1]["is_end"] is True
    assert sent[-1]["is_final"] is False
    assert "VAD chunk_size" in sent[-1]["error"]


def test_end_ack_rejects_unsupported_mode():
    vad_calls = []
    _, asr_calls, online_calls, sent = _run_server("bogus", vad_calls=vad_calls)

    assert vad_calls == []
    assert asr_calls == []
    assert online_calls == []
    assert sent[-1]["is_end"] is True
    assert sent[-1]["is_final"] is False
    assert "unsupported mode" in sent[-1]["error"]


@pytest.mark.parametrize("error", [None, FakeConnectionClosed, RuntimeError])
def test_connection_exit_releases_only_that_session(error):
    class Connection(FakeWebSocket):
        async def __anext__(self):
            if error is not None:
                raise error()
            raise StopAsyncIteration

    websocket = Connection()
    other = FakeWebSocket()
    resets = []
    namespace = _server_namespace([], [], reset_calls=resets)
    namespace["websocket_users"].add(other)
    serve = _load_async_function(SERVER_PATH, "ws_serve", namespace)

    asyncio.run(serve(websocket))

    assert namespace["websocket_users"] == {other}
    assert resets == [websocket]
    assert websocket.closed and not other.closed


def test_cancelled_session_is_unregistered_even_if_close_fails():
    async def exercise():
        reading = asyncio.Event()
        resets = []
        namespace = _server_namespace([], [], reset_calls=resets)
        users = namespace["websocket_users"]
        serve = _load_async_function(SERVER_PATH, "ws_serve", namespace)

        class Connection(FakeWebSocket):
            async def __anext__(self):
                reading.set()
                await asyncio.Future()

            async def close(self):
                raise OSError("transport closed")

        websocket = Connection()
        task = asyncio.create_task(serve(websocket))
        await asyncio.wait_for(reading.wait(), timeout=2)
        assert websocket in users
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert websocket not in users
        assert resets == [websocket]

    asyncio.run(exercise())


def test_invalid_state_resets_and_unregisters_connection():
    audio = b"\x01\x00" * 160
    incoming = [
        json.dumps(
            {
                "mode": "offline",
                "chunk_interval": 10,
                "audio_fs": 16000,
                "wav_name": "sample",
                "is_speaking": True,
                "chunk_size": [5, 10, 5],
            }
        ),
        audio,
        json.dumps({"is_speaking": False, "is_end": True}),
    ]

    class InvalidStateWebSocket(FakeWebSocket):
        async def send(self, message):
            raise FakeInvalidState

    websocket = InvalidStateWebSocket(incoming)
    reset_calls = []
    namespace = _server_namespace([], [], reset_calls=reset_calls)
    ws_serve = _load_async_function(SERVER_PATH, "ws_serve", namespace)

    asyncio.run(ws_serve(websocket))

    assert reset_calls == [websocket]
    assert websocket.closed is True
    assert websocket not in namespace["websocket_users"]


def test_old_end_control_without_is_end_remains_supported():
    audio, asr_calls, online_calls, sent = _run_server("offline", send_end_ack=False)

    assert asr_calls == [audio]
    assert online_calls == []
    assert not any(message.get("is_end") for message in sent)


def test_end_ack_reports_inference_failure():
    _, asr_calls, _, sent = _run_server(
        "offline", asr_error=RuntimeError("offline inference failed")
    )

    assert len(asr_calls) == 1
    assert sent[-1]["is_end"] is True
    assert sent[-1]["is_final"] is False
    assert "offline inference failed" in sent[-1]["error"]


def test_end_ack_preserves_earlier_online_inference_failure():
    _, _, online_calls, sent = _run_server(
        "online",
        chunk_interval=1,
        online_error_once=RuntimeError("streaming chunk failed"),
    )

    assert len(online_calls) == 2
    assert sent[-1]["is_end"] is True
    assert sent[-1]["is_final"] is False
    assert "streaming chunk failed" in sent[-1]["error"]


def test_end_ack_preserves_earlier_offline_inference_failure():
    _, asr_calls, _, sent = _run_server(
        "offline",
        vad_results=[(0, 10)],
        asr_error_once=RuntimeError("offline segment failed"),
    )

    assert len(asr_calls) == 2
    assert sent[-1]["is_end"] is True
    assert sent[-1]["is_final"] is False
    assert "offline segment failed" in sent[-1]["error"]


def test_online_final_with_empty_audio_still_flushes_model_cache():
    calls = []

    async def run_blocking(function, model, audio, status, sem):
        calls.append((function, model, audio, status, sem))
        return [{"text": ""}]

    namespace = {
        "json": json,
        "run_blocking": run_blocking,
        "_generate_sync": object(),
        "model_asr_streaming": object(),
        "SEM_ASR_ONLINE": object(),
    }
    async_asr_online = _load_async_function(SERVER_PATH, "async_asr_online", namespace)
    websocket = FakeWebSocket()
    websocket.mode = "online"
    websocket.wav_name = "sample"
    websocket.is_speaking = False
    websocket.status_dict_asr_online = {"cache": {"partial": True}, "is_final": True}

    asyncio.run(async_asr_online(websocket, b""))

    assert len(calls) == 1
    assert calls[0][2] == b""


def test_offline_result_send_failure_propagates_to_the_caller():
    generate_sync = object()
    speaker_sync = object()

    async def run_blocking(function, *args, sem):
        if function is generate_sync:
            return [{"text": "final text"}]
        if function is speaker_sync:
            return "unknown", 0.0
        raise AssertionError("unexpected blocking function")

    namespace = {
        "json": json,
        "run_blocking": run_blocking,
        "_generate_sync": generate_sync,
        "_sv_and_match_sync": speaker_sync,
        "model_asr": object(),
        "model_punc": None,
        "SEM_ASR_OFFLINE": object(),
        "SEM_SV": object(),
        "args": SimpleNamespace(speaker_db_reload_sec=60),
        "to_python": lambda value: value,
    }
    async_asr = _load_async_function(SERVER_PATH, "async_asr", namespace)

    class FailingResultWebSocket(FakeWebSocket):
        async def send(self, message):
            raise RuntimeError("result send failed")

    websocket = FailingResultWebSocket()
    websocket.mode = "offline"
    websocket.wav_name = "sample"
    websocket.status_dict_asr = {}
    websocket.status_dict_punc = {"cache": {}}

    with pytest.raises(RuntimeError, match="result send failed"):
        asyncio.run(async_asr(websocket, b"\x01\x00"))


def _client_namespace(args, websocket):
    return {
        "asyncio": asyncio,
        "json": json,
        "os": __import__("os"),
        "time": __import__("time"),
        "args": args,
        "websocket": websocket,
        "voices": None,
        "offline_msg_done": False,
        "latency_first_audio_time": {},
        "latency_last_audio_time": {},
        "latency_first_text_printed": {},
    }


@pytest.mark.parametrize("input_kind", ["direct", "direct-space", "scp-space", "scp-unkeyed"])
def test_file_sender_waits_for_protocol_ack_instead_of_fixed_sleep(tmp_path, input_kind):
    filename = "sample clip.pcm" if input_kind.endswith("-space") else "sample.pcm"
    pcm_path = tmp_path / filename
    pcm_path.write_bytes(b"\x01\x00" * 160)
    audio_in = pcm_path
    expected_key = "demo"
    if input_kind.startswith("scp-"):
        audio_in = tmp_path / "files.scp"
        expected_key = "clip1" if input_kind == "scp-space" else "demo"
        prefix = "clip1\t" if input_kind == "scp-space" else ""
        audio_in.write_text(prefix + str(pcm_path) + "\n", encoding="utf-8")
    websocket = FakeWebSocket()
    args = SimpleNamespace(
        audio_in=str(audio_in),
        hotword="",
        audio_fs=16000,
        use_itn=1,
        chunk_size=[5, 10, 5],
        chunk_interval=10,
        encoder_chunk_look_back=4,
        decoder_chunk_look_back=0,
        mode="offline",
        send_without_sleep=True,
        result_timeout=1.0,
    )
    namespace = _client_namespace(args, websocket)
    record_from_scp = _load_async_function(CLIENT_PATH, "record_from_scp", namespace)

    async def exercise():
        completed = asyncio.Queue()
        task = asyncio.create_task(record_from_scp(0, 1, completed))
        try:
            for _ in range(100):
                if any(
                    isinstance(message, str) and json.loads(message).get("is_end")
                    for message in websocket.sent
                ):
                    break
                await asyncio.sleep(0)

            assert not task.done()
            completed.put_nowait({"is_end": True, "is_final": True})
            await asyncio.wait_for(task, timeout=0.2)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())

    end_message = json.loads(websocket.sent[-1])
    assert json.loads(websocket.sent[0])["wav_name"] == expected_key
    assert b"".join(msg for msg in websocket.sent if isinstance(msg, bytes)) == pcm_path.read_bytes()
    assert end_message == {"is_speaking": False, "is_end": True}
    assert websocket.closed is True


@pytest.mark.parametrize("mode", ["offline", "cpp-offline"])
def test_mixed_scp_files_send_their_own_metadata_and_frames(tmp_path, monkeypatch, mode):
    pcm = b"\x01\x00" * 1000
    # A mono 16 kHz FLAC containing 16 silent samples.
    flac = bytes.fromhex(
        "664c6143000000221000100000000c00000c03e800f00000001070bc8f4b72a86921468bf8e8441dce51"
        "84000028200000007265666572656e6365206c6962464c414320312e332e3320323031393038303400000000"
        "fff86508000fd80000002685"
    )
    files = [
        ("telephone.wav", 8000, "pcm", [960, 960, 80]),
        ("microphone.pcm", 16000, "pcm", [1920, 80]),
        ("encoded.flac", 16000, "others", [len(flac)]),
        ("microphone.wav", 16000, "pcm", [1920, 80]),
    ]
    for name, rate, _, _ in files:
        path = tmp_path / name
        if path.suffix == ".wav":
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
        else:
            path.write_bytes(pcm if path.suffix == ".pcm" else flac)

    if mode == "cpp-offline":
        files.reverse()
    manifest = tmp_path / "mixed.scp"
    manifest.write_text(
        "".join(f"{name} {tmp_path / name}\n" for name, *_ in files),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", [
        str(CLIENT_PATH), "--audio_in", str(manifest), "--audio_fs", "16000",
        "--mode", mode, "--send_without_sleep", "--result_timeout", "1",
    ])
    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(
        exceptions=SimpleNamespace(ConnectionClosedOK=FakeConnectionClosed)
    ))
    client = runpy.run_path(str(CLIENT_PATH))
    record = client["record_from_scp"]

    class CompletingWebSocket(FakeWebSocket):
        def __init__(self):
            super().__init__()
            self.replies = asyncio.Queue()

        async def send(self, message):
            await super().send(message)
            if isinstance(message, bytes):
                return
            control = json.loads(message)
            if control.get("is_speaking"):
                self.wav_name = control["wav_name"]
            elif mode == "cpp-offline":
                self.replies.put_nowait(json.dumps({
                    "mode": "offline", "wav_name": self.wav_name,
                    "text": "done", "is_final": False,
                }))
            else:
                self.replies.put_nowait(json.dumps({"is_end": True, "is_final": True}))

        async def recv(self):
            reply = await self.replies.get()
            if reply is None:
                raise FakeConnectionClosed
            return reply

        async def close(self):
            await super().close()
            self.replies.put_nowait(None)

    async def exercise():
        websocket = CompletingWebSocket()
        record.__globals__["websocket"] = websocket
        completed = asyncio.Queue()
        request = client["CppFileRequest"](mode) if mode == "cpp-offline" else None
        await asyncio.gather(
            record(0, len(files), completed, request),
            client["message"]("0", None, completed, request),
        )
        return iter(websocket.sent)

    sent = asyncio.run(exercise())
    for name, rate, wav_format, lengths in files:
        control = json.loads(next(sent))
        assert (control["wav_name"], control["audio_fs"], control["wav_format"]) == (
            name, rate, wav_format,
        )
        frames = [next(sent) for _ in lengths]
        assert [len(frame) for frame in frames] == lengths
        assert b"".join(frames) == (pcm if wav_format == "pcm" else flac)
        assert json.loads(next(sent)) == {"is_speaking": False, "is_end": True}
    assert list(sent) == []


def test_file_sender_surfaces_server_error_ack(tmp_path):
    pcm_path = tmp_path / "sample.pcm"
    pcm_path.write_bytes(b"\x01\x00" * 160)
    websocket = FakeWebSocket()
    args = SimpleNamespace(
        audio_in=str(pcm_path),
        hotword="",
        audio_fs=16000,
        use_itn=1,
        chunk_size=[5, 10, 5],
        chunk_interval=10,
        encoder_chunk_look_back=4,
        decoder_chunk_look_back=0,
        mode="offline",
        send_without_sleep=True,
        result_timeout=1.0,
    )
    namespace = _client_namespace(args, websocket)
    record_from_scp = _load_async_function(CLIENT_PATH, "record_from_scp", namespace)

    async def exercise():
        completed = asyncio.Queue()
        task = asyncio.create_task(record_from_scp(0, 1, completed))
        try:
            for _ in range(100):
                if any(
                    isinstance(message, str) and json.loads(message).get("is_end")
                    for message in websocket.sent
                ):
                    break
                await asyncio.sleep(0)

            completed.put_nowait(
                {"is_end": True, "is_final": False, "error": "offline inference failed"}
            )
            with pytest.raises(RuntimeError, match="offline inference failed"):
                await asyncio.wait_for(task, timeout=0.2)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


def test_file_sender_rejects_nonfinal_ack_without_error(tmp_path):
    pcm_path = tmp_path / "sample.pcm"
    pcm_path.write_bytes(b"\x01\x00" * 160)
    websocket = FakeWebSocket()
    args = SimpleNamespace(
        audio_in=str(pcm_path),
        hotword="",
        audio_fs=16000,
        use_itn=1,
        chunk_size=[5, 10, 5],
        chunk_interval=10,
        encoder_chunk_look_back=4,
        decoder_chunk_look_back=0,
        mode="offline",
        send_without_sleep=True,
        result_timeout=1.0,
    )
    namespace = _client_namespace(args, websocket)
    record_from_scp = _load_async_function(CLIENT_PATH, "record_from_scp", namespace)

    async def exercise():
        completed = asyncio.Queue()
        task = asyncio.create_task(record_from_scp(0, 1, completed))
        try:
            for _ in range(100):
                if any(
                    isinstance(message, str) and json.loads(message).get("is_end")
                    for message in websocket.sent
                ):
                    break
                await asyncio.sleep(0)

            completed.put_nowait({"is_end": True, "is_final": False})
            with pytest.raises(RuntimeError, match="did not finalize"):
                await asyncio.wait_for(task, timeout=0.2)
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


def test_file_sender_closes_connection_after_result_timeout(tmp_path):
    pcm_path = tmp_path / "sample.pcm"
    pcm_path.write_bytes(b"\x01\x00" * 160)
    websocket = FakeWebSocket()
    args = SimpleNamespace(
        audio_in=str(pcm_path),
        hotword="",
        audio_fs=16000,
        use_itn=1,
        chunk_size=[5, 10, 5],
        chunk_interval=10,
        encoder_chunk_look_back=4,
        decoder_chunk_look_back=0,
        mode="offline",
        send_without_sleep=True,
        result_timeout=0.01,
    )
    namespace = _client_namespace(args, websocket)
    record_from_scp = _load_async_function(CLIENT_PATH, "record_from_scp", namespace)

    async def exercise():
        completed = asyncio.Queue()
        with pytest.raises(TimeoutError, match="did not acknowledge"):
            await record_from_scp(0, 1, completed)

    asyncio.run(exercise())

    assert websocket.closed is True


def test_receiver_releases_file_sender_only_on_end_acknowledgement(monkeypatch):
    class ReceivingWebSocket(FakeWebSocket):
        async def recv(self):
            try:
                return next(self.incoming)
            except StopIteration:
                raise FakeConnectionClosed

    websocket = ReceivingWebSocket(
        [
            json.dumps(
                {"mode": "offline", "text": "done", "is_final": True, "is_end": True}
            )
        ]
    )
    args = SimpleNamespace(thread_num=1, output_dir=None, words_max_print=10000)
    namespace = _client_namespace(args, websocket)
    namespace.update(
        {
            "websockets": SimpleNamespace(
                exceptions=SimpleNamespace(ConnectionClosedOK=FakeConnectionClosed)
            ),
            "MeetingWriter": object,
            "_iso": lambda ts: str(ts),
        }
    )
    message = _load_async_function(CLIENT_PATH, "message", namespace)
    monkeypatch.setitem(sys.modules, "websockets", namespace["websockets"])

    async def exercise():
        completed = asyncio.Queue()
        await message("0", None, completed)
        acknowledgement = completed.get_nowait()
        assert acknowledgement["is_end"] is True

    asyncio.run(exercise())


def test_receiver_failure_releases_waiting_file_sender(monkeypatch):
    class ReceivingWebSocket(FakeWebSocket):
        async def recv(self):
            try:
                return next(self.incoming)
            except StopIteration:
                raise FakeConnectionClosed

    websocket = ReceivingWebSocket(["not-json"])
    args = SimpleNamespace(thread_num=1, output_dir=None, words_max_print=10000)
    namespace = _client_namespace(args, websocket)
    namespace.update(
        {
            "websockets": SimpleNamespace(
                exceptions=SimpleNamespace(ConnectionClosedOK=FakeConnectionClosed)
            ),
            "MeetingWriter": object,
            "_iso": lambda ts: str(ts),
        }
    )
    message = _load_async_function(CLIENT_PATH, "message", namespace)
    monkeypatch.setitem(sys.modules, "websockets", namespace["websockets"])

    async def exercise():
        completed = asyncio.Queue()
        await message("0", None, completed)
        failure = completed.get_nowait()
        assert "receiver failed" in failure["error"]

    asyncio.run(exercise())


def test_readme_documents_file_completion_acknowledgement():
    readme = README_PATH.read_text(encoding="utf-8")

    assert "--result_timeout" in readme
    assert '"is_speaking": false, "is_end": true' in readme
    assert '"is_end": true, "is_final": true' in readme
    assert '"is_final": false, "error"' in readme


def _load_function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[name]


@pytest.mark.parametrize(
    "segments, expected",
    [
        ([], []),
        ([[240, -1]], [("start", 240)]),
        ([[-1, 3250]], [("end", 3250)]),
        ([[100, 900]], [("start", 100), ("end", 900)]),
        # Streaming FSMN VAD output for one chunk in which a long utterance is
        # split at max_single_segment_time: one segment ends, the next begins.
        ([[-1, 3250], [3250, -1]], [("end", 3250), ("start", 3250)]),
        ([[100, 900], [1200, -1]], [("start", 100), ("end", 900), ("start", 1200)]),
        # Two closed intervals in one chunk: both ends are kept, in order.
        ([[-1, 700], [850, 1050]], [("end", 700), ("start", 850), ("end", 1050)]),
    ],
)
def test_vad_boundaries_keep_every_boundary_of_a_chunk_in_order(segments, expected):
    vad_boundaries = _load_function(SERVER_PATH, "_vad_boundaries", {})

    assert vad_boundaries(segments) == expected


PACKET_MS = 600
BYTES_PER_MS = 16000 * 2 // 1000  # mono 16 kHz, 16-bit PCM


def _ms(start_ms, end_ms):
    return slice(start_ms * BYTES_PER_MS, end_ms * BYTES_PER_MS)


def _run_with_raw_vad(mode, pcm, raw_vad_outputs, max_segment_ms=None):
    """Run ws_serve with the real async_vad and duration calculation.

    raw_vad_outputs holds the streaming VAD "value" for each packet; the ASR
    stubs record the exact bytes they receive.
    """
    packet_bytes = PACKET_MS * BYTES_PER_MS
    packets = [pcm[i : i + packet_bytes] for i in range(0, len(pcm), packet_bytes)]
    config = {
        "mode": mode,
        "chunk_interval": 10,
        "audio_fs": 16000,
        "wav_name": "sample",
        "is_speaking": True,
        "chunk_size": [5, 10, 5],
    }
    incoming = [
        json.dumps(config),
        *packets,
        json.dumps({"is_speaking": False, "is_end": True}),
    ]
    raw_vad_outputs = iter(raw_vad_outputs)

    async def run_blocking(fn, *args, sem=None, **kwargs):
        return [{"value": next(raw_vad_outputs, [])}]

    asr_calls = []
    online_calls = []
    namespace = _server_namespace(asr_calls, online_calls)
    namespace.update(
        run_blocking=run_blocking,
        _generate_sync=None,
        model_vad=SimpleNamespace(
            model=SimpleNamespace(
                vad_opts=SimpleNamespace(max_single_segment_time=max_segment_ms)
            )
        ),
        SEM_VAD=None,
    )
    tree = ast.parse(SERVER_PATH.read_text(encoding="utf-8"))
    for helper in ("_pcm_duration_ms", "_vad_boundaries"):
        if any(getattr(node, "name", None) == helper for node in tree.body):
            _load_function(SERVER_PATH, helper, namespace)
    namespace["async_vad"] = _load_async_function(SERVER_PATH, "async_vad", namespace)
    ws_serve = _load_async_function(SERVER_PATH, "ws_serve", namespace)
    websocket = FakeWebSocket(incoming)

    asyncio.run(ws_serve(websocket))

    sent = [json.loads(message) for message in websocket.sent]
    assert sent[-1]["is_end"] is True and sent[-1]["is_final"] is True
    return asr_calls


def _distinct_pcm(duration_ms):
    # Every sample differs, so a duplicated or missing sample changes the bytes.
    samples = array.array("h", range(duration_ms * 16))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _intervals_ms(pcm, calls):
    """Name each ASR input by the [start, end) ms interval of pcm it equals."""
    intervals = []
    for audio in calls:
        start = pcm.find(audio) if audio else -1
        if start < 0 or start % BYTES_PER_MS or len(audio) % BYTES_PER_MS:
            intervals.append(("not a slice of the input", len(audio)))
        else:
            intervals.append(
                (start // BYTES_PER_MS, (start + len(audio)) // BYTES_PER_MS)
            )
    return intervals


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_vad_split_inside_a_packet_sends_each_sample_once(mode):
    pcm = _distinct_pcm(1800)
    # 600 ms packets. Speech starts at 0; the second packet closes the segment
    # at 850 ms and opens the next one at the same point; input ends at 1800 ms.
    asr_calls = _run_with_raw_vad(
        mode, pcm, [[[0, -1]], [[-1, 850], [850, -1]], []]
    )

    assert _intervals_ms(pcm, asr_calls) == [(0, 850), (850, 1800)]
    assert asr_calls == [pcm[_ms(0, 850)], pcm[_ms(850, 1800)]]
    assert b"".join(asr_calls) == pcm


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_two_closed_intervals_in_one_packet_are_sent_separately(mode):
    pcm = _distinct_pcm(1200)
    # With an utterance already open, one VAD result closes it at 700 ms and
    # reports a second complete interval [850, 1050) in the same packet.
    asr_calls = _run_with_raw_vad(
        mode, pcm, [[[0, -1]], [[-1, 700], [850, 1050]]]
    )

    assert _intervals_ms(pcm, asr_calls) == [(0, 700), (850, 1050)]
    assert asr_calls == [pcm[_ms(0, 700)], pcm[_ms(850, 1050)]]


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_vad_split_at_a_packet_edge_sends_each_sample_once(mode):
    pcm = _distinct_pcm(1800)
    asr_calls = _run_with_raw_vad(
        mode, pcm, [[[0, -1]], [[-1, 1200], [1200, -1]], []]
    )

    assert _intervals_ms(pcm, asr_calls) == [(0, 1200), (1200, 1800)]
    assert asr_calls == [pcm[_ms(0, 1200)], pcm[_ms(1200, 1800)]]
    assert b"".join(asr_calls) == pcm


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_vad_start_inside_a_packet_is_sliced_at_its_sample(mode):
    pcm = _distinct_pcm(1800)
    asr_calls = _run_with_raw_vad(
        mode, pcm, [[[250, -1]], [], [[-1, 1500]]]
    )

    assert _intervals_ms(pcm, asr_calls) == [(250, 1500)]
    assert asr_calls == [pcm[_ms(250, 1500)]]


@pytest.mark.parametrize("mode", ["offline", "2pass"])
@pytest.mark.parametrize("duration", [1200, 1230])
def test_vad_forced_split_keeps_short_unconfirmed_tail_at_eof(mode, duration):
    # A duration limit can fire before the detector has enough frames to
    # confirm the next start. The client may finish inside that window.
    pcm = _distinct_pcm(duration)
    calls = _run_with_raw_vad(
        mode, pcm, [[], [[200, 1110]]], max_segment_ms=900
    )
    assert calls == [pcm[_ms(200, 1110)], pcm[_ms(1110, duration)]]


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_vad_confirmed_start_takes_precedence_over_provisional_tail(mode):
    pcm = _distinct_pcm(1800)
    calls = _run_with_raw_vad(
        mode, pcm, [[], [[200, 1110]], [[1110, -1]]], max_segment_ms=900
    )
    assert calls == [pcm[_ms(200, 1110)], pcm[_ms(1110, 1800)]]


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_vad_ordinary_endpoint_drops_packet_silence(mode):
    pcm = _distinct_pcm(1200)
    calls = _run_with_raw_vad(
        mode, pcm, [[], [[200, 850]]], max_segment_ms=900
    )
    assert calls == [pcm[_ms(200, 850)]]


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_vad_end_without_start_does_not_consume_following_speech(mode):
    pcm = _distinct_pcm(1800)
    calls = _run_with_raw_vad(
        mode, pcm, [[], [[-1, 850], [850, -1]], []]
    )
    assert calls == [pcm[_ms(0, 850)], pcm[_ms(850, 1800)]]


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_eof_skips_silent_pcm_without_vad_boundaries(mode):
    silence = bytes(PACKET_MS * BYTES_PER_MS)
    assert _run_with_raw_vad(mode, silence, [[]]) == []


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_eof_does_not_transcribe_silence_after_a_completed_segment(mode):
    speech = _distinct_pcm(PACKET_MS)
    silence = bytes(len(speech))
    calls = _run_with_raw_vad(mode, speech + silence, [[[0, PACKET_MS]], []])
    assert calls == [speech]


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_leading_silence_does_not_shift_a_later_speech_start(mode):
    speech = _distinct_pcm(PACKET_MS)
    silence = bytes(len(speech))
    calls = _run_with_raw_vad(mode, silence + speech, [[], [[PACKET_MS, -1]]])
    assert calls == [speech]


@pytest.mark.parametrize("mode", ["offline", "2pass"])
def test_eof_preserves_a_quiet_unconfirmed_tail_byte_for_byte(mode):
    speech = _distinct_pcm(PACKET_MS)
    tail = bytes(10 * BYTES_PER_MS) + b"\x01\x00"
    calls = _run_with_raw_vad(mode, speech + tail, [[[0, PACKET_MS]], []])
    assert calls == [speech, tail]
