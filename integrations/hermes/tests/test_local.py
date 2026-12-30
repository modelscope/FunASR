"""Offline protocol checks. Run with the Hermes Python environment."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

source = Path(__file__).resolve().parents[1] / "funasr-local" / "__init__.py"
spec = importlib.util.spec_from_file_location("local_speech", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LocalSpeechTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "private recording.ogg"
        self.path.write_bytes(b"OggS voice data")
        self.policy = Mock()
        self.policy.check_read.return_value = None
        self.settings = {}
        services = SimpleNamespace(policy=self.policy, settings=self.settings)
        self.provider, = (factory(services) for factory in module.plugin.speech_factories)
        self.requests = []
        self.health = httpx.Response(200, json={"status": "ok", "models_loaded": ["sensevoice"]})
        self.result = httpx.Response(200, json={"text": "  開燈  "})
        client = httpx.Client

        def send(request):
            self.requests.append(request)
            self.assertEqual(request.url.host, "127.0.0.1")
            self.assertNotIn("authorization", request.headers)
            return self.health if request.method == "GET" else self.result

        def local(**kwargs):
            self.assertFalse(kwargs["trust_env"])
            self.assertFalse(kwargs["follow_redirects"])
            return client(transport=httpx.MockTransport(send), **kwargs)

        self.client = self.enterContext(patch.object(module.httpx, "Client", side_effect=local))

    def test_picker_does_not_contact_server(self):
        self.assertEqual(self.provider.name, "funasr")
        self.assertEqual(self.provider.default_model(), "sensevoice")
        self.assertTrue(self.provider.is_available())
        self.assertIn("fun-asr-nano", {m["id"] for m in self.provider.list_models()})
        self.client.assert_not_called()

    def test_voice_message(self):
        self.settings["port"] = 18235
        result = self.provider.transcribe(str(self.path), language="yue-HK", prompt="private vocabulary")
        self.assertEqual(result, {"success": True, "transcript": "開燈", "provider": "funasr"})
        self.policy.check_read.assert_called_once_with(self.path.resolve())
        health, request = self.requests
        self.assertEqual(health.url.path, "/health")
        self.assertEqual(request.url, "http://127.0.0.1:18235/v1/audio/transcriptions")
        self.assertIn(b'filename="audio.ogg"', request.content)
        for part in [b"OggS voice data", b"sensevoice", b"yue"]:
            self.assertIn(part, request.content)
        self.assertNotIn(b"private", request.content)

    def test_sensevoice_language_hints(self):
        for locale, expected in [
            ("zh_HK", "yue"),
            ("zh-Hant-HK", "yue"),
            ("zh-CN", "zh"),
            ("en-US", "en"),
        ]:
            with self.subTest(locale=locale):
                result = self.provider.transcribe(str(self.path), language=locale)
                self.assertTrue(result["success"])
                self.assertIn(b'name="language"\r\n\r\n' + expected.encode() + b"\r\n", self.requests[-1].content)

    def test_recorded_dictation(self):
        self.result = httpx.Response(200, json={"text": ""})
        result = self.provider.transcribe(str(self.path), model="fun-asr-nano", language="auto")
        self.assertTrue(result["success"])
        self.assertEqual(result["transcript"], "")
        request = self.requests[-1]
        self.assertEqual(request.url.port, 8000)
        self.assertNotIn(b'name="language"', request.content)
        self.assertIn(b"fun-asr-nano", request.content)

    def assert_failure(self, **kwargs):
        result = self.provider.transcribe(str(self.path), **kwargs)
        self.assertFalse(result["success"])
        self.assertEqual(result["transcript"], "")
        self.assertEqual(result["provider"], "funasr")
        self.assertTrue(result["error"])
        self.assertNotIn("private", str(result))
        return result["error"]

    def test_invalid_options_and_denied_recording(self):
        for port in [0, 65536, True, "private.example"]:
            self.settings["port"] = port
            self.assert_failure()
        self.settings.clear()
        self.assert_failure(model="private")
        self.assert_failure(language="invalid")
        self.policy.check_read.return_value = "private"
        self.assert_failure()
        self.path.unlink()
        self.assert_failure()
        self.client.assert_not_called()

    def test_wrong_listener_or_redirect_never_gets_audio(self):
        for self.health in [
            httpx.Response(200, json={"status": "ok"}),
            httpx.Response(302, headers={"location": "https://private.example/"}),
            httpx.Response(200, text="private"),
        ]:
            self.assert_failure()
        self.assertEqual([r.method for r in self.requests], ["GET"] * 3)

    def test_server_errors_are_sanitized(self):
        for self.result in [
            httpx.Response(307, headers={"location": "https://private.example/"}),
            httpx.Response(500, text="private"),
            httpx.Response(200, json={"text": None}),
            httpx.Response(200, text="private"),
        ]:
            self.assert_failure()
        self.assertEqual(len(self.requests), 8)
        self.client.side_effect = httpx.ConnectError("private")
        self.assertIn("funasr-server", self.assert_failure())
        self.client.side_effect = httpx.ReadTimeout("private")
        self.assertIn("timed out", self.assert_failure())


if __name__ == "__main__":
    unittest.main()
