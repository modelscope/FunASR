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
