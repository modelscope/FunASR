"""Local SenseVoice backend for SpeechRecognition's opt-in plugin loader."""

import re
from functools import lru_cache
from threading import Lock

from speech_recognition import Recognizer
from speech_recognition.exceptions import SetupError, UnknownValueError
from speech_recognition.experimental.plugins import hookimpl

_LOCK = Lock()


@lru_cache(maxsize=1)
def _model(model, device):
    try:
        from funasr import AutoModel
    except (ImportError, OSError) as exc:
        raise SetupError(
            "Cannot load FunASR. Check funasr and matching torch and torchaudio "
            f"builds for your platform. {exc}"
        ) from exc
    return AutoModel(model=model, device=device, disable_update=True)


def recognize_funasr(
    self,
    audio_data,
    model="iic/SenseVoiceSmall",
    *,
    device="cpu",
    language="auto",
    use_itn=True,
):
    """Transcribe one AudioData utterance using SenseVoiceSmall, returning plain text.

    Pass a local model directory for offline use. The default model downloads
    on first use. Calls share the most recent model and run one at a time.
    """
    if language not in ("auto", "zh", "en", "yue", "ja", "ko"):
        raise ValueError("language must be auto, zh, en, yue, ja or ko")
    raw = audio_data.get_raw_data(convert_rate=16000, convert_width=2)
    if not raw:
        raise UnknownValueError()

    import numpy as np

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    samples *= 1 / 32768
    # AutoModel mutates inference options. Keep concurrent callbacks separate.
    with _LOCK:
        result = _model(model, device).generate(
            input=samples, cache={}, language=language, use_itn=use_itn
        )
    text = re.sub(r"<\|[^|]*\|>", "", result[0]["text"]).strip() if result else ""
    if not text:
        raise UnknownValueError()
    return text


@hookimpl
def recognizer_methods():
    if hasattr(Recognizer, "recognize_funasr"):
        return []
    return [("recognize_funasr", recognize_funasr)]
