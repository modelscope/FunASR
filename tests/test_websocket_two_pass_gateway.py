"""Exercise the example on loopback without models, audio hardware or API keys."""

import asyncio
import io
import json
import unittest
import wave
from unittest.mock import patch

import websockets

from runtime.python.websocket import two_pass_gateway as gateway


def recording(rate=16000):
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", ""))
        audio.writeframes(b"\x01\x00" * 961)
    data.seek(0)
    return wave.open(data, "rb")


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def replay(self, replies, *, early=False, stall=False, drop=False, rate=16000):
        self.events = []
        self.sent = []

        async def peer(ws):
            async for raw in ws:
                frame = json.loads(raw) if isinstance(raw, str) else raw
                self.sent.append(frame)
                if early or (isinstance(frame, dict) and frame.get("is_end")):
                    for reply in replies:
                        await ws.send(json.dumps({"wav_name": "meeting", **reply}))
                    if drop:
                        ws.transport.abort()
                    if stall:
                        await ws.wait_closed()
                    return

        async with websockets.serve(peer, "127.0.0.1", 0, subprotocols=["binary"]) as server:
            port = server.sockets[0].getsockname()[1]
            with recording(rate) as audio:
                async with websockets.connect(
                    f"ws://127.0.0.1:{port}", subprotocols=["binary"]
                ) as ws:
                    try:
                        await gateway.stream(ws, audio, self.events.append, grace=0.15 if stall else 2)
                    finally:
                        await ws.close()

    async def test_pacing_accounts_for_send_latency(self):
        now = 0.0
        starts = []

        class Sender:
            async def send(self, data):
                nonlocal now
                starts.append(round(now, 3))
                now += 0.015

        async def sleep(delay):
            nonlocal now
            self.assertGreaterEqual(delay, 0)
            now += delay

        with recording() as audio, patch.object(gateway, "monotonic", lambda: now):
            with patch.object(asyncio, "sleep", sleep):
                await gateway.send_pcm(Sender(), audio, audio.getnframes())
        self.assertEqual(starts, [0.0, 0.06])
        self.assertAlmostEqual(now, 0.075)

    async def test_two_corrections_and_empty_end(self):
        partial = {"mode": "2pass-online", "is_final": False}
        final = {"mode": "2pass-offline", "is_final": True}
        metadata = {"timestamp": [[20, 90]], "spk_name": "unknown", "spk_score": 0.0}
        await self.replay([
            {**partial, "text": "门"},
            {**partial, "text": "电"},
            {**final, "text": "门店", **metadata},
            {**partial, "text": "榜"},
            {**final, "text": "榜单"},
            {"mode": "2pass", "is_end": True, "is_final": True},
        ])
        self.assertEqual(self.sent[0]["mode"], "2pass")
        self.assertEqual(self.sent[0]["audio_fs"], 16000)
        self.assertEqual(self.sent[1:-1], [b"\x01\x00" * 960, b"\x01\x00"])
        self.assertEqual(self.sent[-1], {"is_speaking": False, "is_end": True})
        self.assertEqual(self.events, [
            {"event": "partial", "segment": 1, "text": "门"},
            {"event": "partial", "segment": 1, "text": "门电"},
            {"event": "segment", "segment": 1, "text": "门店", **metadata},
            {"event": "partial", "segment": 2, "text": "榜"},
            {"event": "segment", "segment": 2, "text": "榜单"},
            {"event": "done"},
        ])

    async def test_empty_correction_clears_only_the_preview(self):
        await self.replay([
            {"mode": "2pass-offline", "is_final": True, "text": "保留"},
            {"mode": "2pass-online", "text": "临时"},
            {"mode": "2pass-offline", "is_final": True, "text": ""},
            {"mode": "2pass", "is_end": True, "is_final": True},
        ])
        self.assertEqual([e["text"] for e in self.events if e["event"] == "segment"], ["保留", ""])
        self.assertEqual(self.events[-1], {"event": "done"})

    async def test_close_before_ack_is_not_success(self):
        with self.assertRaisesRegex(RuntimeError, "closed before"):
            await self.replay([{"mode": "2pass-offline", "is_final": True, "text": "一"}])
        self.assertEqual([e["event"] for e in self.events], ["segment"])

    async def test_error_or_missing_correction_is_not_success(self):
        ack = {"mode": "2pass", "is_end": True, "is_final": True}
        for replies in [
            [{**ack, "error": "failed", "is_final": False}],
            [{**ack, "is_final": False}],
            [{"mode": "2pass-online", "text": "draft"}, ack],
            [{**ack, "wav_name": "other"}],
            [{**ack, "text": "unexpected transcript"}],
            [{**ack, "mode": "2pass-offline"}],
        ]:
            with self.subTest(replies=replies):
                with self.assertRaises((ValueError, RuntimeError)):
                    await self.replay(replies)
                self.assertNotIn({"event": "done"}, self.events)

    async def test_early_ack(self):
        with self.assertRaisesRegex(RuntimeError, "Invalid end"):
            await self.replay([{"mode": "2pass", "is_end": True, "is_final": True}], early=True)

    async def test_dropped_connection(self):
        with self.assertRaises(websockets.ConnectionClosedError):
            await self.replay([], drop=True)
        self.assertEqual(self.events, [])

    async def test_timeout(self):
        with self.assertRaisesRegex(RuntimeError, "Timed out"):
            await self.replay([], stall=True)

    async def test_bad_sample_rate(self):
        with self.assertRaisesRegex(ValueError, "PCM16"):
            await self.replay([], rate=8000)
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
