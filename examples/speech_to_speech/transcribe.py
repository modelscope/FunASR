"""Transcribe a single 16 kHz mono PCM16 WAV with the speech-to-speech SenseVoice backend."""
import argparse
import wave
from queue import Queue
from threading import Event

import numpy as np

from speech_to_speech.pipeline.messages import VADAudio
from speech_to_speech.STT.sense_voice_handler import SenseVoiceSTTHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("--model", default="FunAudioLLM/SenseVoiceSmall", help="Model ID or local checkpoint directory")
    parser.add_argument("--language", default="zh", choices=["auto", "zh", "en", "yue", "ja", "ko"])
    args = parser.parse_args()
    with wave.open(args.wav, "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            parser.error("Use a 16 kHz mono PCM16 WAV")
        audio = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768.0

    handler = SenseVoiceSTTHandler(
        Event(),
        Queue(),
        Queue(),
        setup_kwargs={"model_name": args.model, "device": "cpu", "language": args.language},
    )
    try:
        (result,) = handler.process(VADAudio(audio=audio, mode="final"))
        print(result.text)
    finally:
        handler.cleanup()


if __name__ == "__main__":
    main()
