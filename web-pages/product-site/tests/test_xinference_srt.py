"""Offline tests: python -m pytest web-pages/product-site/tests/test_xinference_srt.py"""

import asyncio
import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, InvalidStatus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "workflows"))
import xinference_srt as app


def final(silent=False):
    return {
        "is_final": True,
        "duration_ms": 225,
        "text": "" if silent else "你好。Test",
        "sentences": [] if silent else [
            {"start": 10, "end": 95, "text": "你好。"},
            {"start": 173, "end": 225, "text": "Test"},
        ],
        "partial": "",
    }


def url(server):
    return f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"


class Formats(unittest.TestCase):
    def test_endpoint(self):
        for host in ["127.0.0.1", "localhost", "[::1]"]:
            self.assertEqual(app.socket_url("http://" + host, "m"), f"ws://{host}/v1/models/m/realtime")
        self.assertEqual(app.socket_url("https://example.org/p/v1/", "x y"),
                         "wss://example.org/p/v1/models/x%20y/realtime")
        for endpoint in ("http://example.org", "ws://localhost", "https://u@host", "https://host?x", ""):
            with self.assertRaises(ValueError):
                app.socket_url(endpoint, "m")
        for uid in ("", "..", "a/b"):
            with self.assertRaises(ValueError):
                app.socket_url(app.DEFAULT_ENDPOINT, uid)

    def test_timestamps(self):
        self.assertEqual(app.stamp(3661203), "01:01:01,203")
        self.assertEqual(app.render_srt(final(True), 225), "")
        for changes in [{"duration_ms": 100}, {"sentences": []}, {"text": ""}]:
            with self.assertRaises(ValueError):
                app.render_srt(final() | changes, 225)
        for start, end in [(94, 200), (99, 226), (120, 120), ("95", 123)]:
            data = final()
            data["sentences"][1].update(start=start, end=end)
            with self.assertRaises(ValueError):
                app.render_srt(data, 225)


class Loopback(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "输入 文件.wav"
        self.pcm = b"\x01\x00" * 3601
        self.write()
        clean = patch.dict(os.environ, XINFERENCE_API_KEY="")
        clean.start()
        self.addCleanup(clean.stop)

    def write(self, rate=16000):
        with wave.open(str(self.path), "wb") as f:
            f.setparams((1, 2, rate, 0, "NONE", ""))
            f.writeframes(self.pcm)

    async def cli(self, endpoint):
        proc = await asyncio.create_subprocess_exec(
            sys.executable, app.__file__, str(self.path), "--model-uid", "nano", "--endpoint", endpoint,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), 12)
        return proc.returncode, stdout, stderr

    async def run_case(self, case):
        seen = []

        async def handler(ws):
            async def event(kind, **kwargs):
                await ws.send(json.dumps(dict(event=kind, session_id="s1", **kwargs)))

            seen.append((ws.request.path, "Authorization" in ws.request.headers, json.loads(await ws.recv())))
            await event("session.started", protocol_version=1, task="audio.transcription")
            start = asyncio.get_running_loop().time()
            blocks = [await ws.recv()]
            await event("output", seq=1, data={"partial": "draft", "is_final": False, "sentences": []})
            blocks.extend([await ws.recv(), await ws.recv()])
            stop = json.loads(await ws.recv())
            seen.append((blocks, stop, asyncio.get_running_loop().time() - start))
            if case == "error":
                return await event("error", code="timeout", detail="ignore this")
            if case == "missing":
                return await event("session.closed", reason="completed")
            await event("output", seq=2, data=final(case == "silence"))
            if case == "disconnect":
                return
            if case == "duplicate":
                return await event("output", seq=3, data=final())
            await event("session.closed", reason="cancelled" if case == "cancel" else "completed")

        async with serve(handler, "127.0.0.1", 0) as server:
            result = await self.cli(url(server))
        self.assertEqual(seen[0], ("/v1/models/nano/realtime", False, app.START))
        blocks, stop, elapsed = seen[1]
        self.assertEqual([len(p) for p in blocks], [3200, 3200, 802])
        self.assertEqual(b"".join(blocks), self.pcm)
        self.assertEqual(stop, {"event": "input.end"})
        self.assertGreaterEqual(elapsed, 0.18)
        return result

    async def test_final_only(self):
        code, out, _ = await self.run_case("ok")
        self.assertEqual(code, 0)
        self.assertEqual(out.decode("utf-8"), "1\n00:00:00,010 --> 00:00:00,095\n你好。\n\n"
                                             "2\n00:00:00,173 --> 00:00:00,225\nTest\n\n")

    async def test_silence(self):
        self.pcm = bytes(len(self.pcm))
        self.write()
        code, out, _ = await self.run_case("silence")
        self.assertEqual((code, out), (0, b""))

    async def test_failure_leaves_no_cues(self):
        for case in ("missing", "cancel", "duplicate", "error", "disconnect"):
            with self.subTest(case=case):
                code, out, err = await self.run_case(case)
                self.assertNotEqual(code, 0)
                self.assertEqual(out, b"")
                self.assertTrue(err)

    async def test_bad_audio(self):
        self.write(8000)
        with self.assertRaisesRegex(ValueError, "16 kHz"):
            await app.transcribe(self.path, "nano")
        self.pcm = b""
        self.write()
        with self.assertRaisesRegex(ValueError, "nonempty"):
            await app.transcribe(self.path, "nano")

    async def test_premature_or_misrouted_output(self):
        for case in ("early", "seq", "session"):
            with self.subTest(case=case):
                async def handler(ws):
                    await ws.recv()
                    await ws.send(json.dumps(dict(event="session.started", session_id="s1",
                                                  protocol_version=1, task="audio.transcription")))
                    await ws.recv()
                    await ws.send(json.dumps(dict(
                        event="output", session_id="other" if case == "session" else "s1",
                        seq=2 if case == "seq" else 1, data=final(),
                    )))
                    await ws.wait_closed()

                async with serve(handler, "127.0.0.1", 0) as server:
                    code, out, _ = await self.cli(url(server))
                self.assertNotEqual(code, 0)
                self.assertEqual(out, b"")

    async def test_truncated_wav_never_commits(self):
        self.path.write_bytes(self.path.read_bytes()[:-4])
        received, closed = [], []

        async def handler(ws):
            await ws.recv()
            await ws.send(json.dumps(dict(event="session.started", session_id="s1",
                                          protocol_version=1, task="audio.transcription")))
            try:
                while True:
                    received.append(await ws.recv())
            except ConnectionClosed:
                closed.append(ws.close_code)

        async with serve(handler, "127.0.0.1", 0) as server:
            code, out, err = await self.cli(url(server))
        self.assertNotEqual(code, 0)
        self.assertIn(b"Truncated WAV", err)
        self.assertEqual(out, b"")
        self.assertEqual(received, [self.pcm[:3200], self.pcm[3200:6400]])
        # 15 closes normally, 17 signals the client-side read error.
        self.assertIn(closed, [[1000], [1011]])

    async def test_not_a_realtime_model(self):
        async def handler(ws):
            await ws.recv()
            await ws.send(json.dumps(dict(event="error", code="unsupported_task")))

        async with serve(handler, "127.0.0.1", 0) as server:
            code, out, err = await self.cli(url(server))
        self.assertNotEqual(code, 0)
        self.assertEqual(out, b"")
        self.assertIn(b"realtime enabled", err)

    async def test_redirect_refused(self):
        requests = []

        def reject(ws, request):
            requests.append((request.path, request.headers.get("Authorization") == "Bearer fixture"))
            response = ws.respond(307, "Redirect")
            response.headers["Location"] = "/unexpected"
            return response

        with patch.dict(os.environ, XINFERENCE_API_KEY="fixture"):
            async with serve(None, "127.0.0.1", 0, process_request=reject) as server:
                with self.assertRaises(InvalidStatus):
                    await app.transcribe(self.path, "nano", url(server))
        self.assertEqual(requests, [("/v1/models/nano/realtime", True)])


if __name__ == "__main__":
    unittest.main()
