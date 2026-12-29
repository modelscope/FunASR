"""Local microphone captions with FastRTC and FunASR's SenseVoiceSmall."""

import argparse
import re
from threading import Lock

import gradio as gr
import numpy as np
import soundfile as sf
from fastrtc import (
    AdditionalOutputs,
    AlgoOptions,
    ReplyOnPause,
    Stream,
    audio_to_float32,
)
from funasr import AutoModel
from numpy.typing import NDArray
from scipy.signal import resample_poly


class SenseVoiceSTT:
    """FastRTC STTModel for mono or channels-first audio."""

    def __init__(self, model: str = "iic/SenseVoiceSmall"):
        self.model = AutoModel(
            model=model, device="cpu", disable_update=True, trust_remote_code=False
        )
        self.lock = Lock()

    def stt(self, audio: tuple[int, NDArray[np.int16 | np.float32]]) -> str:
        rate, samples = audio
        if rate <= 0 or samples.ndim not in (1, 2):
            raise ValueError("Expected a positive sample rate and channels-first audio")
        if not samples.size:
            return ""
        signal = audio_to_float32(samples)
        if signal.ndim == 2:
            signal = signal.mean(axis=0)
        if not np.isfinite(signal).all():
            raise ValueError("Audio contains non-finite samples")
        if rate != 16000:
            signal = resample_poly(signal, 16000, rate)

        # AutoModel updates its inference options. Serialize calls across sessions.
        with self.lock:
            results = self.model.generate(input=signal, language="auto", use_itn=True)
        # SenseVoice prefixes the transcript with language and sound event tags.
        return (
            re.sub(r"<\|[^|>]+\|>", "", results[0]["text"]).strip() if results else ""
        )


def create_stream(stt: SenseVoiceSTT, handler=ReplyOnPause) -> Stream:
    def transcribe(audio):
        text = stt.stt(audio)
        if text:
            yield AdditionalOutputs(text)

    return Stream(
        handler(
            transcribe,
            input_sample_rate=16000,
            algo_options=AlgoOptions(max_continuous_speech_s=30),
        ),
        modality="audio",
        mode="send",
        ui_args={"title": "Local captions with SenseVoice"},
        additional_outputs=[gr.Textbox(label="Transcript", lines=8)],
        additional_outputs_handler=lambda old, new: ((old or "") + "\n" + new).strip(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="iic/SenseVoiceSmall", help="Model ID or local directory"
    )
    parser.add_argument(
        "--file", help="Transcribe a short recording without a microphone"
    )
    args = parser.parse_args()
    stt = SenseVoiceSTT(args.model)
    if args.file:
        data, rate = sf.read(args.file, dtype="float32", always_2d=True)
        print(stt.stt((rate, data.T)))
    else:
        create_stream(stt).ui.launch()
