"""Opensky command WAVs should only reach the local SenseVoice model."""

import os
import unittest
from unittest.mock import patch

import httpx

from examples.openai_api import opensky


class OpenskyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=opensky.app), base_url="http://127.0.0.1"
        )
        self.addAsyncCleanup(self.client.aclose)
        self.audio = b"RIFF\0\0\0\0WAVEtest"

    async def send(self, **form):
        return await self.client.post(
            "/inference", data=form, files={"file": ("command.wav", self.audio, "audio/wav")}
        )

    async def test_health_and_command(self):
        self.assertEqual((await self.client.get("/health")).json()["status"], "ok")
        result = ([{"text": "<|zh|>你好"}], 0)
        with patch.object(opensky.server, "run_model", return_value=result) as run:
            response = await self.send(
                language="zh", model="other", translate="false", temperature="0"
            )
        self.assertEqual(response.json(), {"text": "你好"})
        run.assert_called_once_with("sensevoice", self.audio, ".wav", "zh", None)

    async def test_empty_result_is_not_a_command(self):
        with patch.object(opensky.server, "run_model", return_value=([{"text": ""}], 0)):
            response = await self.send(response_format="verbose_json")
        self.assertEqual(response.json()["text"], "")

    async def test_reject_other_inputs_before_inference(self):
        with patch.object(opensky.server, "run_model") as run:
            for form in ({"translate": "true"}, {"response_format": "srt"}, {"language": "fr"}):
                self.assertEqual((await self.send(**form)).status_code, 400)
            self.audio = b"not a recording"
            self.assertEqual((await self.send()).status_code, 400)
            browser = await self.client.post("/inference", headers={"Origin": "null"})
            self.assertEqual(browser.status_code, 403)
            self.assertEqual((await self.client.post("/v1/audio/transcriptions")).status_code, 404)
            run.assert_not_called()


class LaunchTests(unittest.TestCase):
    def test_loads_only_sensevoice_and_binds_to_the_configured_loopback_port(self):
        with patch.dict(os.environ, {"OPENSKY_WHISPER_PORT": "8278"}):
            with patch.object(opensky.server, "load_model") as load:
                with patch.object(opensky.uvicorn, "run") as start:
                    opensky.main()
        load.assert_called_once_with("sensevoice")
        start.assert_called_once_with(opensky.app, host="127.0.0.1", port=8278)

    def test_rejects_invalid_opensky_port_before_loading(self):
        with patch.object(opensky.server, "load_model") as load:
            for port in ("0", "08178", "localhost", "65536"):
                with patch.dict(os.environ, {"OPENSKY_WHISPER_PORT": port}):
                    with self.assertRaises(SystemExit):
                        opensky.main()
            load.assert_not_called()
