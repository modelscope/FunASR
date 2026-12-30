"""Offline protocol checks for the New API transcription channel."""

import asyncio
import base64
import importlib.util
import io
import json
import sys
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

PATH = Path(__file__).parents[1] / "runtime/python/websocket/new_api_realtime.py"
SPEC = importlib.util.spec_from_file_location("new_api_realtime", PATH)
api = importlib.util.module_from_spec(SPEC)
try:
    SPEC.loader.exec_module(api)
except ModuleNotFoundError as exc:
    if not exc.name.startswith("websockets"):
        raise
    api = None


class Socket:
    def __init__(self):
        self.inbox = asyncio.Queue()
        self.sent = []

    def queue(self, **fields):
        self.inbox.put_nowait(json.dumps(fields))

    async def recv(self):
        value = await self.inbox.get()
        if isinstance(value, Exception):
            raise value
        return value

    async def send(self, value):
        self.sent.append(json.loads(value) if isinstance(value, str) else value)


@unittest.skipUnless(api and sys.version_info >= (3, 11), "requires Python 3.11 and websockets>=15")
class RealtimeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = Socket()
        self.backend = Socket()

    async def run_relay(self):
        await asyncio.wait_for(api.relay(self.client, self.backend), timeout=2)

    def append(self, pcm):
        self.client.queue(type="input_audio_buffer.append", audio=base64.b64encode(pcm).decode())

    def finish(self, *events, streaming=()):
        if not streaming:
            self.client.queue(type="input_audio_buffer.commit")
        # The native server responds to the stop control frame, not a timer.
        send = self.backend.send

        async def respond(value):
            nonlocal streaming
            await send(value)
            if streaming and isinstance(value, bytes):
                # Only a real audio frame can produce a preview. Commit after
                # the first frame, regardless of which task is scheduled first.
                for event in streaming:
                    self.backend.queue(**event)
                streaming = ()
                self.client.queue(type="input_audio_buffer.commit")
            if isinstance(value, str) and json.loads(value).get("is_end"):
                for event in events:
                    self.backend.queue(**event)
                self.backend.queue(is_end=True, is_final=True)

        self.backend.send = respond

    async def test_frames_revisions_metadata_and_two_segments(self):
        pcm = b"\x00\x01" * (api.FRAME + 1)
        self.append(pcm[:12])
        self.append(pcm[12:])
        metadata = dict(timestamp=[[0, 60]], sentence_info=[], spk_name="Lee", spk_score=0.9)
        self.finish(
            dict(mode="2pass-offline", text="二", is_final=True),
            streaming=(
                dict(mode="2pass-online", text="门"),
                dict(mode="2pass-online", text="电"),
                dict(mode="2pass-offline", text="门店", is_final=True, **metadata),
            ),
        )
        await self.run_relay()
        start, *frames, end = self.backend.sent
        self.assertEqual((start["audio_fs"], start["mode"]), (24000, "2pass"))
        self.assertEqual([len(frame) for frame in frames], [api.FRAME, api.FRAME, 2])
        self.assertEqual(b"".join(frames), pcm)
        self.assertEqual(end, {"is_speaking": False, "is_end": True})
        session, first, second, final, another, done = self.client.sent
        self.assertEqual(session["session"]["input_audio_format"], "pcm16")
        self.assertEqual(first["delta"] + second["delta"], "门电")
        self.assertEqual(first["item_id"], final["item_id"])
        self.assertEqual(final["type"], api.TRANSCRIPTION + "completed")
        self.assertEqual(final["transcript"], "门店")
        self.assertEqual(final["funasr"], metadata)
        self.assertNotEqual(another["item_id"], final["item_id"])
        self.assertEqual(done, {"type": api.DONE, "segments": 2})

    async def test_silence_completes_without_a_segment(self):
        self.append(b"\x01\x00" * 10)
        self.finish()
        await self.run_relay()
        self.assertEqual(self.client.sent[-1], {"type": api.DONE, "segments": 0})

    async def test_digital_silence_never_emits_words(self):
        self.append(bytes(api.FRAME))
        self.finish(
            dict(mode="2pass-online", text="preview"),
            dict(mode="2pass-offline", text="hallucinated", is_final=True),
        )
        await self.run_relay()
        self.assertEqual(self.client.sent[1:], [{"type": api.DONE, "segments": 0}])

    async def test_leading_silence_does_not_drop_speech(self):
        self.append(bytes(api.FRAME))
        self.append(b"\x00\x01")
        self.finish(dict(mode="2pass-offline", text="speech", is_final=True))
        await self.run_relay()
        self.assertEqual(self.client.sent[-2]["transcript"], "speech")

    async def test_empty_correction_is_final(self):
        self.append(b"\x01\x00" * 10)
        self.finish(
            dict(mode="2pass-online", text="draft"),
            dict(mode="2pass-offline", text="", is_final=True),
        )
        await self.run_relay()
        self.assertEqual(self.client.sent[-2]["transcript"], "")

    async def test_missing_final_is_not_success(self):
        self.append(b"\x01\x00" * 10)
        self.finish(dict(mode="2pass-online", text="draft"))
        with self.assertRaises(ValueError):
            await self.run_relay()
        self.assertNotIn(api.DONE, [event["type"] for event in self.client.sent])

    async def test_early_end_and_backend_errors(self):
        for event in (dict(is_end=True, is_final=True), dict(error="failed"), dict(text=3)):
            self.backend.queue(**event)
            with self.assertRaises(ValueError):
                await self.run_relay()

    async def test_disconnect_after_segment_is_not_success(self):
        self.backend.queue(mode="2pass-offline", is_final=True, text="segment")
        self.backend.inbox.put_nowait(ConnectionError())
        with self.assertRaises(ConnectionError):
            await self.run_relay()
        self.assertNotIn(api.DONE, [event["type"] for event in self.client.sent])

    async def test_wav_commit_follows_audio_clock_and_last_frame(self):
        # Simulate slow sends. Sleeping for the full chunk after each send
        # would delay the final commit by 200 ms for this short recording.
        now = 0.0
        ws = self.client
        ws.queue(type="session.created")
        original = ws.send

        async def send(raw):
            nonlocal now
            await original(raw)
            if ws.sent[-1]["type"] == "input_audio_buffer.append":
                now += 0.1
            else:
                ws.queue(type=api.DONE, segments=0)

        async def advance(delay):
            nonlocal now
            self.assertGreaterEqual(delay, 0)
            now += delay

        ws.send = send
        raw = io.BytesIO()
        with wave.open(raw, "wb") as writer:
            writer.setparams((1, 2, api.RATE, 0, "NONE", ""))
            writer.writeframes(bytes(api.RATE))
        raw.seek(0)
        with wave.open(raw, "rb") as wav, patch.object(api, "monotonic", lambda: now), \
                patch.object(api.asyncio, "sleep", advance), redirect_stdout(io.StringIO()):
            await asyncio.wait_for(api.transcribe(ws, wav), timeout=2)
        self.assertEqual([event["type"] for event in ws.sent],
                         ["input_audio_buffer.append"] * 2 + ["input_audio_buffer.commit"])
        self.assertEqual([len(base64.b64decode(e["audio"])) for e in ws.sent[:2]],
                         [17280, 6720])
        self.assertAlmostEqual(now, 0.5)

    async def test_invalid_client_frames(self):
        for raw in (
            b"\x00\x00",
            "[]",
            "invalid",
            '{"type":"input_audio_buffer.commit"}',
            '{"type":"session.update"}',
            '{"type":"input_audio_buffer.append","audio":"!"}',
            '{"type":"input_audio_buffer.append","audio":"YQ=="}',
        ):
            self.client.inbox.put_nowait(raw)
            with self.assertRaises(ValueError):
                await self.run_relay()

    async def start_direct(self, config=None, key="example", origin=None, hang=False):
        import websockets

        if int(websockets.__version__.split(".")[0]) < 15:
            self.skipTest("loopback tests use websockets 15+")
        self.disconnected = asyncio.Event()
        self.received = []
        self.first_frame = asyncio.Event()

        async def backend(ws):
            self.assertEqual(ws.subprotocol, "binary")
            self.assertEqual(json.loads(await ws.recv())["audio_fs"], 24000)
            audio = bytearray()
            self.received.append(audio)
            async for raw in ws:
                if isinstance(raw, bytes):
                    audio.extend(raw)
                    if len(audio) == api.FRAME:
                        await api.send(ws, mode="2pass-online", text="中")
                        self.first_frame.set()
                else:
                    self.assertEqual(json.loads(raw), {"is_end": True, "is_speaking": False})
                    if hang:
                        await ws.wait_closed()
                        self.disconnected.set()
                        return
                    for _ in range(2):
                        await api.send(ws, mode="2pass-online", text="文")
                        await api.send(ws, mode="2pass-offline", text="中文。", is_final=True)
                    await api.send(ws, mode="2pass", wav_name="realtime", is_end=True, is_final=True)
                    return

        native = await self.enterAsyncContext(api.serve(backend, api.HOST, 0, subprotocols=["binary"]))
        channel = await self.enterAsyncContext(
            api.channel("example", 0, native.sockets[0].getsockname()[1], dictation=True)
        )
        self.address = f"ws://{api.HOST}:{channel.sockets[0].getsockname()[1]}"
        ws = await self.enterAsyncContext(
            api.connect(
                self.address + api.DICTATION_PATH, origin=origin, proxy=None,
                additional_headers={"Authorization": f"Bearer {key}"},
            )
        )
        await api.send(ws, type="session.update", session={
            "type": "transcription",
            "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": api.MODEL, "language": "zh"},
                "turn_detection": None,
                **(config or {}),
            }},
        })
        return ws

    async def event(self, ws, kind):
        data = json.loads(await asyncio.wait_for(ws.recv(), 3))
        self.assertEqual(data["type"], kind)
        return data

    async def test_dictation_two_manual_turns_keep_repeated_segments(self):
        ws = await self.start_direct()
        await self.event(ws, "session.updated")
        previous = None
        for i in (1, 2):
            pcm = bytes([i, 0]) * (api.FRAME // 2 + 1)
            await api.send(ws, type="input_audio_buffer.append", audio=base64.b64encode(pcm).decode())
            await asyncio.wait_for(self.first_frame.wait(), 2)
            self.first_frame.clear()
            await api.send(ws, type="input_audio_buffer.commit")
            ack = await self.event(ws, "input_audio_buffer.committed")
            self.assertEqual(ack["previous_item_id"], previous)
            self.assertNotEqual(ack["item_id"], previous)
            previous = ack["item_id"]
            draft = ""
            for _ in range(3):
                delta = await self.event(ws, api.TRANSCRIPTION + "delta")
                self.assertEqual(delta["item_id"], previous)
                draft += delta["delta"]
            self.assertEqual(draft, "中文文")
            done = await self.event(ws, api.TRANSCRIPTION + "completed")
            self.assertEqual(done["item_id"], previous)
            self.assertEqual(done["transcript"], "中文。中文。")
            self.assertEqual(self.received[i - 1], pcm)

    async def test_clear_discards_uncommitted_preview_and_zero_turn_has_no_words(self):
        ws = await self.start_direct()
        await self.event(ws, "session.updated")
        await api.send(ws, type="input_audio_buffer.commit")
        err = await self.event(ws, "error")
        self.assertEqual(err["error"]["code"], "input_audio_buffer_commit_empty")
        pcm = base64.b64encode(b"X" * api.FRAME).decode()
        await api.send(ws, type="input_audio_buffer.append", audio=pcm)
        await asyncio.wait_for(self.first_frame.wait(), 2)
        await api.send(ws, type="input_audio_buffer.clear")
        await self.event(ws, "input_audio_buffer.cleared")
        silence = base64.b64encode(bytes(api.FRAME)).decode()
        await api.send(ws, type="input_audio_buffer.append", audio=silence)
        await api.send(ws, type="input_audio_buffer.commit")
        self.assertIsNone((await self.event(ws, "input_audio_buffer.committed"))["previous_item_id"])
        final = await self.event(ws, api.TRANSCRIPTION + "completed")
        self.assertEqual(final["transcript"], "")

    async def test_dictation_rejects_incompatible_settings_before_audio(self):
        for config in (
            {"format": {"type": "audio/pcm", "rate": 16000}},
            {"transcription": {"model": "different"}},
            {"turn_detection": {"type": "server_vad"}},
            {"transcription": None},
        ):
            with self.subTest(config=config):
                ws = await self.start_direct(config)
                await self.event(ws, "error")
                self.assertEqual(self.received, [])

    async def test_dictation_releases_a_stalled_backend_when_the_client_leaves(self):
        ws = await self.start_direct(hang=True)
        await self.event(ws, "session.updated")
        await api.send(ws, type="input_audio_buffer.append", audio="AQA=")
        await api.send(ws, type="input_audio_buffer.commit")
        await self.event(ws, "input_audio_buffer.committed")
        await ws.close()
        await asyncio.wait_for(self.disconnected.wait(), 3)

    async def test_dictation_auth_and_routes_are_separate(self):
        from websockets.exceptions import InvalidStatus
        for kwargs in ({"key": "wrong"}, {"origin": "https://example.org"}):
            with self.assertRaises(InvalidStatus):
                await self.start_direct(**kwargs)
        with self.assertRaises(InvalidStatus):
            async with api.connect(
                self.address + api.PATH, proxy=None, additional_headers={"Authorization": "Bearer example"}
            ):
                self.fail("a dictation listener cannot act as a gateway channel")

if __name__ == "__main__":
    unittest.main()
