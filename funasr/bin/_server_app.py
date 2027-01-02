"""FunASR Server — unified vLLM-based inference service.

Provides OpenAI-compatible API (/v1/audio/transcriptions) and REST API (/asr).
Uses vLLM for Fun-ASR-Nano (GPU) or AutoModel for supported models, including
MOSS-Transcribe-Diarize's joint transcription and anonymous speaker labels.
"""

import asyncio
import functools
import io
import os
import re
import shutil
import subprocess
import time
import unicodedata
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import soundfile as sf

from funasr.bin._subtitle_response import render_subtitles, sentence_segments
from funasr.download.name_maps_from_hub import component_hub
from funasr.utils.postprocess_utils import _is_unspaced_char

try:
    from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, PlainTextResponse
except ModuleNotFoundError as exc:
    if exc.name != "fastapi":
        raise
    raise ImportError(
        'funasr-server requires FastAPI. Install with: python -m pip install "funasr[server]"'
    ) from exc

logger = logging.getLogger("funasr.server")


PACKAGE_VERSION = (Path(__file__).resolve().parents[1] / "version.txt").read_text().strip()


_LANGUAGE_TAG_RE = re.compile(r"<\|(zh|en|yue|ja|ko)\|>")
MOSS_MODEL_REVISION = "e8681d68e7042738ffca8ac8212bc8fcb1131ab8"
NATIVE_DIARIZATION_MODELS = {"moss-transcribe-diarize"}
N8N_OPENAI_MODEL_ALIAS = "whisper-1"


def extract_language_from_asr_text(text):
    """Extract a SenseVoice language code before special tokens are removed."""
    if not isinstance(text, str):
        return None
    match = _LANGUAGE_TAG_RE.search(text)
    return match.group(1) if match else None


def resolve_transcription_language(requested_language, result):
    """Prefer the caller's language hint, then backend detection, else unknown."""
    if requested_language and requested_language.strip().lower() != "auto":
        return requested_language
    detected_language = result.get("language")
    if isinstance(detected_language, str) and detected_language:
        return detected_language
    return "unknown"


def resolve_openai_transcription_model(requested_model, default_model):
    """Resolve n8n's default and explicit RAGFlow catalog names to local presets."""
    if requested_model == N8N_OPENAI_MODEL_ALIAS:
        return default_model
    if requested_model == "SenseVoiceSmall":
        return "sensevoice"
    if requested_model == "Fun-ASR-MLT-Nano":
        return "fun-asr-mlt-nano"
    return requested_model


def _split_text_for_openai_segments(text: str, max_chars: int = 80):
    """Split unsegmented ASR text into readable OpenAI-compatible cues."""
    text = text.strip()
    if not text:
        return []

    words = text.split()
    if not words:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    parts = []
    current = []
    current_len = 0
    for word in words:
        next_len = len(word) if not current else current_len + 1 + len(word)
        if current and next_len > max_chars:
            parts.append(" ".join(current))
            current = []
            current_len = 0

        current.append(word)
        current_len = len(word) if current_len == 0 else current_len + 1 + len(word)
        if word[-1:] in ".!?;:" and current_len >= max_chars // 2:
            parts.append(" ".join(current))
            current = []
            current_len = 0

    if current:
        parts.append(" ".join(current))

    if any(len(part) > max_chars for part in parts):
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    return parts


def join_segment_texts(texts):
    """Join VAD segment texts, keeping the word boundary between spaced scripts."""
    parts = []
    unspaced = False
    for text in texts:
        if not text:
            continue
        if parts:
            prev = parts[-1]
            decimal = prev.endswith(".") and prev[-2:-1].isdecimal() and text[0].isdecimal()
            if not (
                unspaced
                or _is_unspaced_char(text[0])
                or decimal
                or text[0] in ".,;:!?%…'’”)]}"
                or prev[-1].isspace()
                or text[0].isspace()
            ):
                parts.append(" ")
        parts.append(text)

        # Look past closing punctuation and digits to the script on the left.
        # Digit-only chunks inherit it, e.g. 验证码 | 12 | 34 vs. Room 12 | 34.
        for char in reversed(text):
            if not char.isdecimal() and not unicodedata.category(char).startswith(("P", "M")):
                unspaced = _is_unspaced_char(char)
                break
    return "".join(parts)


def build_openai_fallback_segments(text: str, duration: float, max_chars: int = 80):
    """Build coarse timestamped segments when a backend returns text only."""
    parts = _split_text_for_openai_segments(text, max_chars=max_chars)
    if not parts:
        return []
    if duration <= 0:
        return [{"start": 0.0, "end": 0.0, "text": text.strip()}]
    if len(parts) == 1:
        return [{"start": 0.0, "end": float(duration), "text": parts[0]}]

    total_chars = sum(len(part) for part in parts)
    if total_chars <= 0:
        return [{"start": 0.0, "end": float(duration), "text": text.strip()}]

    segments = []
    consumed = 0
    previous_end = 0.0
    for i, part in enumerate(parts):
        consumed += len(part)
        end = float(duration) if i == len(parts) - 1 else float(duration) * consumed / total_chars
        end = max(end, previous_end)
        segments.append({"start": round(previous_end, 3), "end": round(end, 3), "text": part})
        previous_end = end

    return segments


def _decode_with_ffmpeg(path, input_format):
    """Decode a file to 16 kHz mono float32 samples."""
    # Use the same optional decoder as AutoModel when FFmpeg isn't on PATH.
    executable = shutil.which("ffmpeg")
    if executable is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe

            executable = get_ffmpeg_exe()
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError(
                "FFmpeg is required to decode this audio. Install ffmpeg on PATH "
                "or run python -m pip install imageio-ffmpeg."
            ) from exc
    cmd = [executable, "-nostdin", "-loglevel", "error", "-f", input_format, "-i", path]
    cmd += ["-f", "s16le", "-ac", "1", "-ar", "16000", "-"]
    try:
        pcm = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode(errors="replace")
        raise RuntimeError(f"Failed to decode audio: {message}") from exc
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0


def read_audio(source):
    """Decode uploaded bytes or a file path into (samples, sample_rate).

    libsndfile cannot read M4A, MP4 or WebM, so FFmpeg decodes those formats.
    """
    try:
        return sf.read(io.BytesIO(source) if isinstance(source, bytes) else source)
    except sf.LibsndfileError:
        if isinstance(source, bytes):
            header = source[:8]
        else:
            with open(source, "rb") as audio_file:
                header = audio_file.read(8)
        if header[4:8] == b"ftyp":  # M4A, MP4
            input_format = "mov"
        elif header[:4] == b"\x1a\x45\xdf\xa3":  # WebM
            input_format = "matroska"
        else:
            raise

        if not isinstance(source, bytes):
            return _decode_with_ffmpeg(source, input_format), 16000
        # M4A often stores its index at the end, which FFmpeg cannot reach through a pipe.
        tmp = tempfile.NamedTemporaryFile(delete=False)
        try:
            with tmp:
                tmp.write(source)
            return _decode_with_ffmpeg(tmp.name, input_format), 16000
        finally:
            os.unlink(tmp.name)


def recording_duration(audio_path):
    """Return seconds and any audio decoded to measure the duration."""
    decoded = None
    try:
        duration = float(sf.info(audio_path).duration)
    except Exception:
        try:
            decoded = read_audio(audio_path)
            duration = len(decoded[0]) / decoded[1]
        except Exception:
            duration = 0.0
    return duration, decoded


def prepare_audio_for_inference(audio_data, sr, target_sr=16000):
    """Return mono float32 audio at target_sr for ASR inference."""
    audio_data = np.asarray(audio_data)
    if audio_data.ndim > 1:
        channel_axis = -1 if audio_data.shape[-1] <= audio_data.shape[0] else 0
        audio_data = audio_data.mean(axis=channel_axis)

    if sr != target_sr:
        import librosa
        audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return audio_data.astype(np.float32), sr


def attach_speaker_labels(audio_data, sr, segments, speaker_model, device):
    """Run speaker diarization once and attach labels to timestamped segments."""
    if not segments:
        return segments

    import torch
    from funasr.models.campplus.cluster_backend import ClusterBackend
    from funasr.models.campplus.utils import distribute_spk, postprocess, sv_chunk

    audio_data, sr = prepare_audio_for_inference(audio_data, sr)
    duration = len(audio_data) / sr
    diarization_inputs = []
    segment_indexes = []
    for index, segment in enumerate(segments):
        start = max(float(segment.get("start", 0.0)), 0.0)
        end = min(max(float(segment.get("end", start)), start), duration)
        start_sample = int(start * sr)
        end_sample = int(end * sr)
        if end_sample <= start_sample:
            continue
        diarization_inputs.append([start, end, audio_data[start_sample:end_sample]])
        segment_indexes.append(index)

    chunks = sv_chunk(diarization_inputs, fs=sr)
    if not chunks:
        return segments

    speaker_results = speaker_model.generate(
        input=[chunk[2] for chunk in chunks], cache={}, is_final=True
    )
    embeddings = torch.cat(
        [speaker_result["spk_embedding"] for speaker_result in speaker_results], dim=0
    )
    labels = ClusterBackend(merge_thr=0.78).to(device)(embeddings.cpu(), oracle_num=None)
    if not isinstance(labels, np.ndarray):
        labels = np.asarray(labels)
    speaker_timeline = postprocess(
        sorted(chunks, key=lambda chunk: chunk[0]),
        None,
        labels,
        embeddings.detach().cpu().numpy(),
    )
    sentences = [
        {
            "text": segments[index]["text"],
            "start": int(float(segments[index]["start"]) * 1000),
            "end": int(float(segments[index]["end"]) * 1000),
        }
        for index in segment_indexes
    ]
    distribute_spk(sentences, speaker_timeline)
    for index, sentence in zip(segment_indexes, sentences):
        speaker = sentence.get("spk")
        if speaker is not None:
            segments[index]["speaker"] = f"SPK{speaker}"
    return segments


def _attach_sensevoice_words(result, segments):
    """Use the native CTC alignment, preserving absolute VAD offsets."""
    units = result.get("words") or []
    timings = result.get("timestamp") or []
    sentences = result.get("sentence_info") or []
    error = HTTPException(422, "SenseVoice word alignment unavailable. Retry with segment timestamps.")
    if len(units) != len(timings) or len(sentences) != len(segments):
        raise error

    # A text-only VAD region must not shift the following words into its cue.
    words = []
    for sentence, segment in zip(sentences, segments):
        pairs = sentence.get("timestamp")
        offset = len(words)
        if not pairs or pairs != timings[offset:offset + len(pairs)]:
            raise error
        previous = segment["start"]
        for pair in pairs:
            unit = units[len(words)]
            if not isinstance(unit, str) or not unit.strip() or len(pair) != 2:
                raise error
            start, end = pair[0] / 1000, pair[1] / 1000
            if not previous <= start < end <= segment["end"]:
                raise error
            words.append({"word": unit, "start": start, "end": end})
            previous = end
        segment["words"] = words[offset:]
    if len(words) != len(units):
        raise error
    return words


def build_openai_verbose_json(result, requested_language=None):
    """Build OpenAI-compatible verbose JSON while preserving FunASR extensions."""
    segments = []
    for index, segment in enumerate(result.get("segments", [])):
        item = {
            "id": index,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"],
            "words": segment.get("words", []),
        }
        if segment.get("speaker") is not None:
            item["speaker"] = segment["speaker"]
        segments.append(item)

    response = {
        "task": "transcribe",
        "language": resolve_transcription_language(requested_language, result),
        "duration": result.get("duration", 0),
        "text": result["text"],
        "segments": segments,
    }
    if "words" in result:
        response["words"] = result["words"]
    return response


class _UnknownTranscriptionModel(HTTPException):
    """Distinguish an unknown model from other HTTP 400 responses."""


def _transcription_error(exc, message, code, param=None):
    # Keep FastAPI's detail for existing callers. OpenAI SDKs read error.message.
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": param,
                "code": code,
            },
        },
    )


async def _unknown_model(request, exc):
    default = request.app.state.openai_transcription_model
    return _transcription_error(
        exc,
        f"Unknown transcription model. Set model to '{default}' "
        "or choose an ID from GET /v1/models.",
        "model_not_found",
        "model",
    )


async def _not_found(request, exc):
    from fastapi.exception_handlers import http_exception_handler

    hints = {
        "/audio/transcriptions": "Add /v1 to the base URL.",
        "/v1/v1/audio/transcriptions": "Remove /v1 from the base URL. The client adds it.",
        "/v1/audio/transcriptions/audio/transcriptions": (
            "End the base URL at /v1. The client adds /audio/transcriptions."
        ),
    }
    hint = hints.get(request.url.path)
    if request.method == "POST" and hint:
        return _transcription_error(
            exc, f"Expected POST /v1/audio/transcriptions. {hint}", "not_found"
        )
    return await http_exception_handler(request, exc)


def create_app(
    device: str = "cuda",
    preload_model: str = "auto",
    model_path: str = None,
    hub: str = "ms",
    spk_model: str = "cam++",
    cors_origins: Optional[Iterable[str]] = None,
) -> FastAPI:
    explicit_model = preload_model != "auto" or bool(model_path)
    if preload_model == "auto":
        preload_model = "fun-asr-nano" if device.startswith("cuda") else "sensevoice"

    app = FastAPI(
        title="FunASR Server",
        version=PACKAGE_VERSION,
        exception_handlers={_UnknownTranscriptionModel: _unknown_model, 404: _not_found},
    )
    app.state.device = device
    app.state.engine = None
    app.state.vad_model = None
    app.state.spk_model = None
    app.state.spk_model_name = spk_model
    app.state.fallback_models = {}
    app.state.model_path = model_path
    app.state.hub = hub
    # A single worker: AutoModel keeps per-call state, so model calls must not overlap.
    app.state.inference_executor = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="funasr-inference"
    )
    app.state.openai_transcription_model = "custom" if model_path else preload_model
    # Keep legacy form and /asr defaults unless the multilingual preset was selected.
    use_mlt = app.state.openai_transcription_model == "fun-asr-mlt-nano"

    normalized_origins = []
    for origin in cors_origins or []:
        origin = origin.strip()
        if origin and origin not in normalized_origins:
            normalized_origins.append(origin)
    if normalized_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=normalized_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )

    # AutoModel presets that bypass vLLM.
    FALLBACK_CONFIGS = {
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
        "fun-asr-mlt-nano": {
            "model": "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
            "vad_model": "fsmn-vad",
            "vad_kwargs": {"max_single_segment_time": 30000},
            "trust_remote_code": False,
        },
        "moss-transcribe-diarize": {
            "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
            "model_revision": MOSS_MODEL_REVISION,
            "hub": "hf",
            "backend": "hf",
            "trust_remote_code": True,
        },
    }

    def _load_spk_model():
        """Lazily load diarization only when a request opts in with spk=true."""
        if app.state.spk_model is not None:
            return app.state.spk_model
        if not app.state.spk_model_name:
            raise HTTPException(400, "Speaker diarization is disabled; configure --spk-model")

        from funasr import AutoModel

        logger.info(f"Loading speaker model: {app.state.spk_model_name}")
        app.state.spk_model = AutoModel(
            model=app.state.spk_model_name,
            hub=component_hub(app.state.spk_model_name, app.state.hub),
            device=device,
            disable_update=True,
        )
        logger.info("Speaker model ready.")
        return app.state.spk_model

    def _load_vllm_engine():
        """Load Fun-ASR-Nano vLLM engine. Falls back to AutoModel if vLLM unavailable."""
        if app.state.engine is not None or "fun-asr-nano" in app.state.fallback_models:
            return
        try:
            from funasr.models.fun_asr_nano.inference_vllm import FunASRNanoVLLM
            from funasr import AutoModel as _AutoModel

            logger.info("Loading Fun-ASR-Nano vLLM engine...")
            t0 = time.time()
            # Use custom model_path if provided, otherwise default. In both
            # cases, honor the server-level hub selection.
            vllm_model = app.state.model_path if app.state.model_path else "FunAudioLLM/Fun-ASR-Nano-2512"
            vllm_hub = app.state.hub
            engine = FunASRNanoVLLM.from_pretrained(
                model=vllm_model,
                hub=vllm_hub,
                device=device,
                dtype="bf16",
                max_model_len=4096,
                gpu_memory_utilization=0.5,
            )
            logger.info(f"vLLM engine ready in {time.time()-t0:.1f}s")

            logger.info("Loading VAD model...")
            vad_model = _AutoModel(model="fsmn-vad", hub=vllm_hub, device=device, disable_update=True)
            app.state.engine = engine
            app.state.vad_model = vad_model
            app.state.use_vllm = True
            logger.info("VAD ready.")
        except Exception as e:
            logger.warning(f"vLLM failed ({e}), falling back to AutoModel for fun-asr-nano")
            app.state.use_vllm = False
            from funasr import AutoModel
            cfg = {
                "model": app.state.model_path if app.state.model_path else "FunAudioLLM/Fun-ASR-Nano-2512",
                "hub": app.state.hub,
                "trust_remote_code": True,
                "vad_model": "fsmn-vad",
                "vad_kwargs": {"max_single_segment_time": 30000},
                "device": device,
                "disable_update": True,
            }
            app.state.fallback_models["fun-asr-nano"] = AutoModel(**cfg)
            logger.info(f"Fallback AutoModel loaded for fun-asr-nano with model={cfg['model']}, hub={cfg['hub']}.")

    def _load_fallback(name: str):
        """Load a preset via AutoModel."""
        if name in app.state.fallback_models:
            return app.state.fallback_models[name]
        if name not in FALLBACK_CONFIGS and not app.state.model_path:
            return None
        from funasr import AutoModel
        cfg = FALLBACK_CONFIGS.get(name, {}).copy()
        # Override with custom model_path and hub if provided
        if app.state.model_path:
            cfg["model"] = app.state.model_path
            cfg["hub"] = app.state.hub
        elif app.state.hub and "hub" not in cfg:
            cfg["hub"] = app.state.hub
        cfg["device"] = device
        cfg["disable_update"] = True
        logger.info(f"Loading fallback model '{name}' with model={cfg['model']}, hub={cfg['hub']}...")
        model = AutoModel(**cfg)
        app.state.fallback_models[name] = model
        return model

    def _process_vllm(audio_data, sr, language=None, hotwords=None, use_spk=False):
        """Process audio with vLLM engine (Fun-ASR-Nano)."""
        audio_data, sr = prepare_audio_for_inference(audio_data, sr)

        # VAD
        vad_res = app.state.vad_model.generate(input=audio_data, fs=sr)
        segments = vad_res[0].get("value") if vad_res else None
        # An empty VAD list means no speech was detected.
        if not segments and not isinstance(segments, list):
            segments = [[0, int(len(audio_data)*1000/sr)]]

        seg_audios = []
        seg_times = []
        for seg in segments:
            s0 = int(seg[0] * sr / 1000)
            s1 = int(seg[1] * sr / 1000)
            seg_audio = audio_data[s0:s1]
            if len(seg_audio) > sr * 0.3:
                seg_audios.append(seg_audio)
                seg_times.append((seg[0], seg[1]))

        if not seg_audios:
            return {"text": "", "segments": [], "duration": len(audio_data)/sr}

        # repetition_penalty is left at the neutral 1.0: the Fun-ASR-Nano vLLM
        # engine runs in prompt-embeds mode, where any other value crashes the
        # CUDA kernel (see issue #2948 and fun_asr_nano.vllm_utils).
        gen_kwargs = {"max_new_tokens": 500, "repetition_penalty": 1.0}
        if language:
            gen_kwargs["language"] = language
        if hotwords:
            gen_kwargs["hotwords"] = hotwords

        results = app.state.engine.generate(inputs=seg_audios, **gen_kwargs)

        output_segments = []
        full_text_parts = []
        for r, (start_ms, end_ms) in zip(results, seg_times):
            text = r["text"]
            seg_info = {"text": text, "start": start_ms/1000, "end": end_ms/1000}
            if "timestamps" in r:
                offset = start_ms / 1000
                seg_info["words"] = [
                    {"word": ts["token"], "start": ts["start_time"]+offset, "end": ts["end_time"]+offset}
                    for ts in r["timestamps"]
                ]
            output_segments.append(seg_info)
            full_text_parts.append(text)

        if use_spk:
            attach_speaker_labels(
                audio_data,
                sr,
                output_segments,
                _load_spk_model(),
                device,
            )

        return {
            "text": join_segment_texts(full_text_parts),
            "segments": output_segments,
            "duration": len(audio_data) / sr,
        }

    def _process_fallback(
        model_name, audio_path, language=None, use_spk=False, hotwords=None, timing_mode=None
    ):
        """Process one recording via AutoModel."""
        kwargs = {"input": audio_path, "batch_size": 1}
        if model_name == "fun-asr-mlt-nano":
            from funasr._mlt import mlt_options

            try:
                kwargs.update(mlt_options(language))
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        elif language:
            kwargs["language"] = language
        model = _load_fallback(model_name)
        duration, decoded = recording_duration(audio_path)
        if hotwords:
            kwargs["hotwords"] = hotwords
        native_diarization = model_name in NATIVE_DIARIZATION_MODELS
        if (timing_mode or use_spk) and not native_diarization and model_name != "custom":
            kwargs["sentence_timestamp"] = "vad"
            if timing_mode == "word":
                kwargs["output_timestamp"] = True
        result = model.generate(**kwargs)
        raw_text = result[0]["text"]
        detected_language = extract_language_from_asr_text(raw_text)
        text = re.sub(r'<\|[^|]*\|>', '', raw_text).strip()
        segments = sentence_segments(result[0])
        if not segments and text and timing_mode != "subtitle":
            segments = build_openai_fallback_segments(text, duration)
        response = {
            "text": text,
            "segments": segments,
            "duration": duration,
            "language": detected_language,
        }
        if timing_mode == "word":
            response["words"] = _attach_sensevoice_words(result[0], segments)
        if use_spk and not native_diarization and segments:
            audio_data, sr = decoded or read_audio(audio_path)
            attach_speaker_labels(
                audio_data,
                sr,
                segments,
                _load_spk_model(),
                device,
            )
        return response

    def _available_models():
        all_models = ["fun-asr-nano"] + list(FALLBACK_CONFIGS.keys())
        if app.state.model_path:
            all_models.append("custom")
        # Some clients use the first listed model. Keep the legacy order for auto.
        if explicit_model:
            all_models.sort(key=lambda name: name != app.state.openai_transcription_model)
        return all_models

    async def _run_inference(request, func, *args, **kwargs):
        """Run model work off the event loop so other requests, such as /health, are answered.

        Work that still waits for its turn is dropped when the client has disconnected.
        """
        job = app.state.inference_executor.submit(functools.partial(func, *args, **kwargs))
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

    def _process_upload(model_name, content, suffix, **options):
        """Transcribe uploaded bytes with AutoModel, which reads them from a file."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            return _process_fallback(model_name, tmp_path, **options)
        finally:
            os.unlink(tmp_path)

    def _transcribe(model, content, suffix, timing_mode=None, **options):
        if model == "fun-asr-nano":
            _load_vllm_engine()
            if app.state.use_vllm:
                audio_data, sr = read_audio(content)
                return _process_vllm(audio_data, sr, **options)
        # vLLM already returns VAD intervals. Only AutoModel needs this hint.
        return _process_upload(model, content, suffix, timing_mode=timing_mode, **options)

    def _transcribe_with_timing(content, **options):
        if not use_mlt:
            _load_vllm_engine()
        t0 = time.perf_counter()
        model = "fun-asr-mlt-nano" if use_mlt else "fun-asr-nano"
        result = _transcribe(model, content, ".wav", **options)
        return result, time.perf_counter() - t0

    @app.post("/v1/audio/transcriptions")
    async def transcribe(
        file: UploadFile = File(...),
        model: str = Form(default="fun-asr-mlt-nano" if use_mlt else "fun-asr-nano"),
        language: Optional[str] = Form(default=None),
        response_format: Optional[str] = Form(default="json"),
        spk: bool = Form(default=False),
        timestamp_granularities: Optional[List[str]] = Form(default=None),
        timestamp_granularities_array: Optional[List[str]] = Form(
            default=None, alias="timestamp_granularities[]"
        ),
        request: Request = None,
    ):
        model = resolve_openai_transcription_model(
            model, app.state.openai_transcription_model
        )
        available = _available_models()
        if model not in available:
            raise _UnknownTranscriptionModel(
                400, f"Unknown model '{model}'. Available: {', '.join(available)}"
            )

        content = await file.read()

        suffix = os.path.splitext(file.filename)[1] if file.filename else ".wav"
        word_only = False
        options = {}
        if response_format in ("srt", "vtt"):
            options["timing_mode"] = "subtitle"
        elif response_format == "verbose_json":
            requested = (timestamp_granularities or []) + (timestamp_granularities_array or [])
            if model == "sensevoice":
                options["timing_mode"] = "word" if "word" in requested else "segment"
                word_only = "word" in requested and "segment" not in requested and not spk
            elif "segment" in requested and model in ("fun-asr-nano", "paraformer", "paraformer-en"):
                options["timing_mode"] = "segment"
        result = await _run_inference(
            request, _transcribe, model, content, suffix, language=language, use_spk=spk, **options
        )

        if response_format == "verbose_json":
            response = build_openai_verbose_json(result, requested_language=language)
            if word_only:
                # Buzz treats nested word times as centiseconds. Word-only requests
                # use the standard top-level list in seconds without segments.
                del response["segments"]
            return JSONResponse(response)
        elif response_format in ("srt", "vtt"):
            try:
                body, media_type = render_subtitles(
                    response_format, result["text"], result["segments"], result["duration"]
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return PlainTextResponse(body, media_type=media_type)
        elif response_format == "text":
            return PlainTextResponse(result["text"])
        else:
            return JSONResponse({"text": result["text"]})

    @app.post("/asr")
    async def asr_endpoint(
        file: UploadFile = File(...),
        language: Optional[str] = Form(default=None),
        hotwords: str = Form(default=""),
        spk: bool = Form(default=False),
        request: Request = None,
    ):
        """Full-featured ASR endpoint with timestamps and speaker diarization."""
        content = await file.read()
        hw_list = [w.strip() for w in hotwords.split(",") if w.strip()] if hotwords else None

        result, elapsed = await _run_inference(
            request,
            _transcribe_with_timing,
            content,
            language=language,
            hotwords=hw_list,
            use_spk=spk,
        )
        result["processing_time"] = round(elapsed, 3)
        result["rtf"] = round(elapsed / result["duration"], 4) if result.get("duration", 0) > 0 else 0
        return JSONResponse(result)

    # Register upload routes first so FastAPI checks python-multipart before loading weights.
    if app.state.model_path:
        # When custom model_path is provided, use it as the model name for loading
        logger.info(f"Loading custom model: {app.state.model_path} (hub: {app.state.hub})")
        _load_fallback("custom")
    elif preload_model == "fun-asr-nano":
        _load_vllm_engine()
    else:
        _load_fallback(preload_model)

    # Model IDs here are local serving aliases. Use their registration time,
    # not a checkpoint date or a new timestamp on each discovery request.
    registered_at = int(time.time())

    @app.get("/v1/models")
    async def list_models():
        data = [
            {"id": name, "object": "model", "created": registered_at, "owned_by": "funasr"}
            for name in _available_models()
        ]
        return JSONResponse({"object": "list", "data": data})

    @app.get("/health")
    async def health():
        loaded = []
        if app.state.engine is not None:
            loaded.append("fun-asr-nano (vLLM)")
        loaded.extend(app.state.fallback_models.keys())
        return {"status": "ok", "device": device, "models_loaded": loaded}

    return app
