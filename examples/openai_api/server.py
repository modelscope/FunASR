"""
FunASR OpenAI-Compatible API Server

Drop-in replacement for OpenAI's /v1/audio/transcriptions endpoint.
Works with any agent framework that supports OpenAI audio API.

Usage:
    python server.py --model sensevoice --device cuda --port 8000
    python server.py --model moss-transcribe-diarize --device cuda:0 --port 8000

Then use with any OpenAI-compatible client:
    curl http://localhost:8000/v1/audio/transcriptions \
      -F file=@audio.wav -F model=sensevoice
"""

import argparse
import asyncio
import tempfile
import time
import os
import re
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="FunASR OpenAI-Compatible API", version="1.0.0")

MODEL_REGISTRY = {}
DEVICE = "cpu"
DEFAULT_MODEL = "sensevoice"
N8N_OPENAI_MODEL_ALIAS = "whisper-1"

# A single worker: AutoModel keeps per-call state, so model calls must not overlap.
INFERENCE_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="funasr-inference")

MODEL_CONFIGS = {
    "sensevoice": {
        "model": "iic/SenseVoiceSmall",
        "vad_model": "fsmn-vad",
        "vad_kwargs": {"max_single_segment_time": 30000},
    },
    "paraformer": {
        "model": "paraformer-zh",
        "vad_model": "fsmn-vad",
        "punc_model": "ct-punc",
    },
    "paraformer-en": {
        "model": "paraformer-en",
        "vad_model": "fsmn-vad",
    },
    "fun-asr-nano": {
        "model": "FunAudioLLM/Fun-ASR-Nano-2512",
        "hub": "hf",
        "trust_remote_code": True,
        "vad_model": "fsmn-vad",
        "vad_kwargs": {"max_single_segment_time": 30000},
    },
    "moss-transcribe-diarize": {
        "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
        "model_revision": "e8681d68e7042738ffca8ac8212bc8fcb1131ab8",
        "hub": "hf",
        "backend": "hf",
        "trust_remote_code": True,
    },
}


def load_model(model_name: str):
    """Load a model and store in registry."""
    if model_name in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_name]

    if model_name not in MODEL_CONFIGS:
        available = list(MODEL_CONFIGS.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")

    from funasr import AutoModel

    cfg = MODEL_CONFIGS[model_name].copy()
    cfg["device"] = DEVICE
    cfg["disable_update"] = True

    logger.info(f"Loading model '{model_name}' on {DEVICE}...")
    t0 = time.time()
    model = AutoModel(**cfg)
    elapsed = time.time() - t0
    logger.info(f"Model '{model_name}' loaded in {elapsed:.1f}s")

    MODEL_REGISTRY[model_name] = model
    return model


def clean_text(text: str) -> str:
    """Remove SenseVoice special tags from output."""
    return re.sub(r'<\|[^|]*\|>', '', text).strip()


def resolve_openai_transcription_model(requested_model: str) -> str:
    """Resolve n8n's default and explicit RAGFlow catalog names to local presets."""
    if requested_model == N8N_OPENAI_MODEL_ALIAS:
        return DEFAULT_MODEL
    if requested_model == "SenseVoiceSmall":
        return "sensevoice"
    return requested_model


def recording_seconds(path):
    """Measure the upload while the worker still owns its temporary file."""
    try:
        from funasr.bin._server_app import recording_duration
    except ImportError:
        # The standalone Dockerfile also installs wheels predating this helper.
        import soundfile as sf

        try:
            return float(sf.info(path).duration)
        except (OSError, RuntimeError):
            pass
    else:
        return recording_duration(path)[0]

    try:
        from funasr.bin._server_app import read_audio

        samples, rate = read_audio(path)
        return len(samples) / rate
    except (ImportError, OSError, RuntimeError, ValueError):
        return 0.0


def run_model(
    model_name: str, content: bytes, suffix: str, language: Optional[str],
    response_format="json", segment_timestamps=False,
):
    """Keep the upload alive until inference finishes, even if the request is cancelled."""
    asr_model = load_model(model_name)
    with tempfile.TemporaryDirectory(prefix="funasr-") as folder:
        path = os.path.join(folder, "audio" + suffix)
        with open(path, "wb") as audio:
            audio.write(content)
        generate_kwargs = {"input": path, "batch_size": 1}
        if language:
            generate_kwargs["language"] = language
        subtitle = response_format in ("srt", "vtt")
        if subtitle:
            try:
                from funasr.bin._subtitle_response import render_subtitles, sentence_segments
                from funasr.bin._server_app import recording_duration
            except ImportError as exc:
                raise HTTPException(
                    501, "Install FunASR from the same source checkout as server.py for SRT and WebVTT."
                ) from exc
        need_intervals = response_format == "verbose_json" and (
            model_name == "sensevoice" or segment_timestamps
        )
        if (subtitle or need_intervals) and model_name != "moss-transcribe-diarize":
            generate_kwargs["sentence_timestamp"] = "vad"
        t0 = time.perf_counter()
        result = asr_model.generate(**generate_kwargs)
        elapsed = time.perf_counter() - t0
        if response_format == "verbose_json":
            return result, {
                "duration": recording_seconds(path),
                "inference_time": round(elapsed, 3),
            }
        if subtitle:
            segments = sentence_segments(result[0])
            duration, _ = recording_duration(path)
            try:
                body, media_type = render_subtitles(
                    response_format, result[0]["text"], segments, duration
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return PlainTextResponse(body, media_type=media_type), None
        return result, None


async def run_in_worker(request, func, *args):
    """Run func in the inference worker, unless the client leaves while it still waits."""
    job = INFERENCE_EXECUTOR.submit(func, *args)
    result = asyncio.wrap_future(job)
    try:
        await asyncio.wait([result], timeout=1)
        while not (job.running() or job.done()):
            # cancel() returns False once the worker has started the job.
            if request is not None and await request.is_disconnected() and job.cancel():
                raise HTTPException(499, "Client disconnected before transcription started")
            await asyncio.wait([result], timeout=1)
        return await result
    finally:
        # asyncio.wait() leaves the job queued when this request is cancelled.
        result.cancel()


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(default="sensevoice"),
    language: Optional[str] = Form(default=None),
    response_format: Optional[str] = Form(default="json"),
    timestamp_granularities: Optional[List[str]] = Form(default=None),
    timestamp_granularities_array: Optional[List[str]] = Form(
        default=None, alias="timestamp_granularities[]"
    ),
    request: Request = None,
):
    """
    OpenAI-compatible audio transcription endpoint.
    
    Accepts the same parameters as OpenAI's /v1/audio/transcriptions:
    - file: Audio file (wav, mp3, flac, m4a, ogg, webm)
    - model: Model to use (sensevoice, paraformer, fun-asr-nano, moss-transcribe-diarize)
    - language: Optional language hint
    - response_format: json, verbose_json, text, srt or vtt
    - timestamp_granularities[]: segment requests speech intervals with verbose_json
    """
    model = resolve_openai_transcription_model(model)

    # Validate model
    if model not in MODEL_CONFIGS:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' not found. Available: {list(MODEL_CONFIGS.keys())}"
        )

    suffix = os.path.splitext(file.filename)[1] if file.filename else ".wav"
    content = await file.read()
    try:
        requested = (timestamp_granularities or []) + (timestamp_granularities_array or [])
        # Cancelling this await does not stop a running worker.
        result, timing = await run_in_worker(
            request, run_model, model, content, suffix, language, response_format,
            "segment" in requested,
        )
        if response_format in ("srt", "vtt"):
            return result

        text = clean_text(result[0]["text"])

        if response_format == "verbose_json":
            segments = []
            for seg in result[0].get("sentence_info") or ():
                segments.append({
                    "start": (seg.get("start") or 0) / 1000.0,
                    "end": (seg.get("end") or 0) / 1000.0,
                    "text": clean_text(seg.get("text") or seg.get("sentence") or ""),
                    "speaker": seg.get("spk"),
                })
            return JSONResponse({
                "text": text,
                "segments": segments,
                "language": language or "auto",
                **timing,
                "model": model,
            })
        elif response_format == "text":
            return PlainTextResponse(text)
        else:
            return JSONResponse({"text": text})

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    models = []
    for name in MODEL_CONFIGS:
        models.append({
            "id": name,
            "object": "model",
            "created": 1700000000,
            "owned_by": "funasr",
            "ready": name in MODEL_REGISTRY,
        })
    return JSONResponse({"object": "list", "data": models})


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "device": DEVICE,
        "models_loaded": list(MODEL_REGISTRY.keys()),
        "models_available": list(MODEL_CONFIGS.keys()),
    }


def main():
    parser = argparse.ArgumentParser(description="FunASR OpenAI-Compatible API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument("--device", default="cuda", help="Device: cuda, cpu, mps")
    parser.add_argument("--model", default="sensevoice", help="Pre-load model at startup")
    args = parser.parse_args()

    global DEFAULT_MODEL, DEVICE
    DEVICE = args.device
    DEFAULT_MODEL = args.model

    # Pre-load default model
    load_model(args.model)

    logger.info(f"FunASR API server starting on http://{args.host}:{args.port}")
    logger.info(f"  Device: {DEVICE}")
    logger.info(f"  Models: {list(MODEL_CONFIGS.keys())}")
    logger.info(f"  Docs:   http://{args.host}:{args.port}/docs")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
