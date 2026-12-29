"""Convert audio streams to timestamped Markdown with local SenseVoice and FSMN-VAD."""

import logging
import os
import re
from functools import lru_cache
from itertools import chain
from threading import Lock

from markitdown import DocumentConverter, DocumentConverterResult, ResourceLimitExceeded

__plugin_interface_version__ = 1
_LOCK = Lock()
_RATE = 16000
_MAX_SECONDS = 30 * 60
_FORMATS = {".wav": "wav", ".mp3": "mp3", ".m4a": "mov", ".mp4": "mov", ".flac": "flac"}
_MIME = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp4": "mov",
    "audio/x-m4a": "mov",
    "video/mp4": "mov",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
}


def _format(info):
    extension = (info.extension or "").lower()
    mime = (info.mimetype or "").partition(";")[0].strip().lower()
    return _FORMATS.get(extension) or _MIME.get(mime)


def _decode(stream, container_format):
    import av
    import numpy as np

    # Read the provided stream only. Do not probe arbitrary URLs or playlists.
    pcm = bytearray()
    resampler = av.AudioResampler(format="flt", layout="mono", rate=_RATE)
    with av.open(
        stream, format=container_format, options={"protocol_whitelist": ""}
    ) as media:
        if not media.streams.audio:
            raise ValueError("No audio track")
        for frame in chain(media.decode(audio=0), (None,)):
            for part in resampler.resample(frame):
                pcm.extend(part.to_ndarray().tobytes())
                if len(pcm) > _MAX_SECONDS * _RATE * 4:
                    raise ResourceLimitExceeded(
                        "Split the recording into clips of at most 30 minutes."
                    )
    if not pcm:
        raise ValueError("No audio samples")
    return np.frombuffer(pcm, dtype=np.float32)


@lru_cache(maxsize=1)
def _load_model(model, vad):
    from funasr import AutoModel

    return AutoModel(
        model=model,
        vad_model=vad,
        vad_kwargs={"max_single_segment_time": 30000},
        device="cpu",
        disable_update=True,
        disable_pbar=True,
    )


def _transcribe(samples):
    with _LOCK:
        model = _load_model(
            os.environ.get("FUNASR_MARKITDOWN_MODEL", "iic/SenseVoiceSmall"),
            os.environ.get("FUNASR_MARKITDOWN_VAD", "fsmn-vad"),
        )
        return model.generate(
            input=samples,
            cache={},
            language="auto",
            use_itn=True,
            batch_size_s=30,
            sentence_timestamp="vad",
        )


def _markdown(results):
    lines = []
    for result in results:
        for segment in result.get("sentence_info") or [result]:
            text = re.sub(r"<\|[^|]*\|>", "", segment.get("text", "")).strip()
            if text:
                if "start" in segment:
                    minutes, seconds = divmod(int(segment["start"]) // 1000, 60)
                    text = f"**{minutes:02d}:{seconds:02d}** {text}"
                lines.append(text)
    return "### Audio Transcript\n\n" + ("\n\n".join(lines) or "[No speech detected]")


class SenseVoiceConverter(DocumentConverter):
    """Handle supported audio before MarkItDown's built-in transcription service."""

    def accepts(self, file_stream, stream_info, **kwargs):
        return _format(stream_info) is not None

    def convert(self, file_stream, stream_info, **kwargs):
        try:
            fmt = _format(stream_info)
            if not fmt:
                raise ValueError("Unsupported media type")
            samples = _decode(file_stream, fmt)
            markdown = _markdown(_transcribe(samples))
        except ResourceLimitExceeded:
            raise
        except Exception as exc:  # noqa: BLE001
            # MarkItDown retries other converters on ordinary exceptions. Returning
            # an explicit failure keeps this audio out of its online recognizer.
            logging.getLogger(__name__).error("Local transcription failed: %s", exc)
            markdown = (
                "### Local transcription failed\n\n"
                "Check the audio track, FunASR installation and local model paths."
            )
        return DocumentConverterResult(markdown=markdown)


def register_converters(markitdown, **kwargs):
    markitdown.register_converter(SenseVoiceConverter(), priority=-1)
