"""Transcribe Hermes recordings on the same machine with funasr-server."""

from pathlib import Path

import httpx
from hermes_sdk import Plugin, Services
from hermes_sdk.providers import TranscriptionProvider


_MODELS = {
    "sensevoice": "SenseVoiceSmall",
    "fun-asr-nano": "Fun-ASR-Nano",
    "fun-asr-mlt-nano": "Fun-ASR-MLT-Nano",
    "paraformer": "Paraformer",
}


def _error(message):
    return {"success": False, "transcript": "", "provider": "funasr", "error": message}


class FunASR(TranscriptionProvider):
    name = "funasr"
    display_name = "FunASR (local)"

    def __init__(self, services: Services):
        self.services = services

    def list_models(self):
        return [{"id": key, "display": title} for key, title in _MODELS.items()]

    def transcribe(self, file_path, *, model=None, language=None, **extra):
        try:
            model = model or self.default_model()
            if model not in _MODELS:
                return _error("Select a model from the FunASR list.")
            port = self.services.settings.get("port", 8000)
            if type(port) is not int or not 1 <= port <= 65535:
                return _error("Set the FunASR port to an integer between 1 and 65535.")
            audio = Path(file_path).resolve(strict=True)
            if self.services.policy.check_read(audio) is not None or not audio.is_file():
                return _error("Hermes cannot read this recording.")

            fields = {"model": model, "response_format": "json"}
            if language and language.lower() != "auto":
                locale = language.lower().replace("_", "-")
                lang = locale.split("-")[0]
                if model == "sensevoice" and locale in {"zh-hk", "zh-hant-hk"}:
                    lang = "yue"
                if model == "sensevoice" and lang not in {"zh", "yue", "en", "ja", "ko"}:
                    return _error("Choose auto, zh, yue, en, ja or ko for SenseVoice.")
                fields["language"] = lang

            # Check the listener before sending any audio. Never inherit proxy
            # settings or follow a redirect, even for a local URL.
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}",
                timeout=httpx.Timeout(120, connect=3),
                trust_env=False,
                follow_redirects=False,
            ) as client:
                health = client.get("/health", timeout=5)
                if health.status_code != 200:
                    return _error("Check that funasr-server is running on the configured port.")
                state = health.json()
                if not isinstance(state, dict) or state.get("status") != "ok" or not isinstance(
                    state.get("models_loaded"), list
                ):
                    return _error("Expected a FunASR server on the configured port.")
                with audio.open("rb") as stream:
                    reply = client.post(
                        "/v1/audio/transcriptions",
                        data=fields,
                        files={"file": ("audio" + audio.suffix, stream, "application/octet-stream")},
                    )
                if reply.status_code != 200:
                    return _error(f"FunASR returned HTTP {reply.status_code}. Check the model and recording.")
                body = reply.json()
                if isinstance(body, dict) and isinstance(body.get("text"), str):
                    return {"provider": self.name, "success": True, "transcript": body["text"].strip()}
                return _error("FunASR did not return a text field.")
        except httpx.TimeoutException:
            return _error("FunASR timed out. Check model loading or try a shorter recording.")
        except httpx.HTTPError:
            return _error("Cannot reach FunASR. Start funasr-server on this machine and check the port.")
        except OSError:
            return _error("Cannot open the recording. Check the file and its permissions.")
        except Exception:
            # A provider error must not expose paths, server responses or audio.
            return _error("Could not transcribe the recording. Check the FunASR server.")


plugin = Plugin()
plugin.speech(FunASR)
