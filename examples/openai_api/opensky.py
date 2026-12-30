"""Local SenseVoice endpoint for Opensky's custom whisper-server setting."""

import os
import re

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

if __package__:
    from . import server
else:
    import server

app = FastAPI(title="SenseVoice for Opensky")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.middleware("http")
async def local_client(request, call_next):
    # Desktop requests come from the main process. Do not accept browser forms.
    if "origin" in request.headers:
        return JSONResponse({"detail": "Use the desktop client."}, status_code=403)
    return await call_next(request)


@app.post("/inference")
async def inference(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    response_format: str = Form("json"),
    translate: bool = Form(False),
):
    """Accept command audio without exposing a client-selectable model."""
    if translate or language not in {"auto", "zh", "en", "ja", "ko", "yue"}:
        raise HTTPException(400, "Choose Automatic or a language supported by SenseVoice.")
    if response_format not in {"json", "verbose_json"}:
        raise HTTPException(400, "Use json or verbose_json.")
    header = await file.read(12)
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise HTTPException(400, "Expected a WAV recording.")
    await file.seek(0)
    file.filename = "command.wav"
    return await server.transcribe(
        file=file, model="sensevoice", language=language, response_format=response_format
    )


def main():
    port = os.environ.get("OPENSKY_WHISPER_PORT") or "8178"
    if not re.fullmatch(r"[1-9][0-9]{0,4}", port) or int(port) > 65535:
        raise SystemExit("Set OPENSKY_WHISPER_PORT to a port between 1 and 65535.")
    server.load_model("sensevoice")
    uvicorn.run(app, host="127.0.0.1", port=int(port))


if __name__ == "__main__":
    main()
