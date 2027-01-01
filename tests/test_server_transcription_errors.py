"""Exercise the HTTP responses consumed by OpenAI-compatible audio clients."""

import pytest


@pytest.fixture
def client(monkeypatch, request):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient

    import funasr
    from funasr.bin._server_app import create_app

    # No network, weights or inference needed for setup errors.
    monkeypatch.setitem(vars(funasr), "AutoModel", lambda **kwargs: object())
    app = create_app(
        device="cpu", preload_model="sensevoice", model_path=getattr(request, "param", None)
    )
    with TestClient(app) as session:
        yield session


@pytest.mark.parametrize(
    "client, default", [(None, "sensevoice"), ("/private/model", "custom")], indirect=["client"]
)
def test_model_error_preserves_detail_and_suggests_server_default(client, default):
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.wav", b"")},
        data={"model": "whisper-small"},
    )
    assert response.status_code == 400
    assert "/private/model" not in response.text
    data = response.json()
    assert data["detail"].startswith("Unknown model 'whisper-small'. Available:")
    error = data["error"]
    assert error["param"] == "model"
    assert default in error["message"]
    assert "/v1/models" in error["message"]


@pytest.mark.parametrize(
    "path, suggestion",
    [
        ("/audio/transcriptions", "Add /v1"),
        ("/v1/v1/audio/transcriptions", "Remove /v1"),
        ("/v1/audio/transcriptions/audio/transcriptions", "End the base URL at /v1"),
    ],
)
def test_transcription_base_url_hint(client, path, suggestion):
    response = client.post(path)
    assert response.status_code == 404
    data = response.json()
    assert data["detail"] == "Not Found"
    assert suggestion in data["error"]["message"]
    assert "/v1/audio/transcriptions" in data["error"]["message"]


def test_unrelated_errors_keep_fastapi_format(client):
    assert client.get("/audio/transcriptions").json() == {"detail": "Not Found"}
    assert client.post("/other").json() == {"detail": "Not Found"}
    response = client.post("/v1/audio/transcriptions")
    assert response.status_code == 422
    assert "error" not in response.json()


@pytest.mark.parametrize("entry", ["packaged", "example"])
@pytest.mark.parametrize("preset", ["paraformer", "paraformer-en", "fun-asr-nano"])
def test_explicit_segment_times_keep_the_pause(monkeypatch, entry, preset):
    """Send both multipart spellings used by subtitle clients to the real routes."""
    import io
    import sys
    import wave

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient

    calls = []

    class Recognizer:
        def generate(self, **options):
            calls.append(options)
            result = {"text": "first second"}
            if options.get("sentence_timestamp") == "vad":
                result["sentence_info"] = [
                    {"start": 50, "end": 250, "text": "first"},
                    {"start": 450, "end": 800, "text": "second"},
                ]
            return [result]

    if entry == "packaged":
        import funasr
        from funasr.bin._server_app import create_app

        monkeypatch.setitem(vars(funasr), "AutoModel", lambda **kwargs: Recognizer())
        # Exercise Nano's fallback even on a host with vLLM installed.
        monkeypatch.setitem(sys.modules, "funasr.models.fun_asr_nano.inference_vllm", None)
        app = create_app(device="cpu", preload_model=preset)
    else:
        pytest.importorskip("uvicorn")
        from examples.openai_api import server

        monkeypatch.setitem(server.MODEL_REGISTRY, preset, Recognizer())
        app = server.app

    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(32000))

    with TestClient(app) as session:

        def transcribe(fmt="verbose_json", **fields):
            response = session.post(
                "/v1/audio/transcriptions",
                files={"file": ("clip.wav", audio.getvalue(), "audio/wav")},
                data={"model": preset, "response_format": fmt, **fields},
            )
            assert response.status_code == 200
            return response.json()

        for fields in (
            {"timestamp_granularities": "segment"},
            {"timestamp_granularities[]": ["segment", "word"]},
            {"timestamp_granularities": "word", "timestamp_granularities[]": "segment"},
        ):
            result = transcribe(**fields)
            assert [(s["start"], s["end"], s["text"]) for s in result["segments"]] == [
                (0.05, 0.25, "first"),
                (0.45, 0.8, "second"),
            ]
            assert "output_timestamp" not in calls[-1]
            assert "words" not in result

        # A later request must not inherit the previous client's timing options.
        assert transcribe()["text"] == "first second"
        assert "sentence_timestamp" not in calls[-1]
        transcribe(timestamp_granularities="word")
        assert "sentence_timestamp" not in calls[-1]
        assert transcribe("json", timestamp_granularities="segment") == {"text": "first second"}
        assert "sentence_timestamp" not in calls[-1]
