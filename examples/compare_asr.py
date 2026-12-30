"""Compare FunASR output fields on a short local recording.

Install with python -m pip install torch torchaudio funasr
Run python compare_asr.py --model sensevoice to download just one model.
Run python compare_asr.py to try all three, or pass your own short WAV.
"""

import argparse
import gc
import json
from pathlib import Path


MODELS = {
    "sensevoice": "iic/SenseVoiceSmall",
    "paraformer": "paraformer-zh",
    "nano": "FunAudioLLM/Fun-ASR-Nano-2512",
}


def transcribe(name, audio):
    from funasr import AutoModel

    model = AutoModel(model=MODELS[name], device="cpu", disable_update=True)
    results = model.generate(input=str(audio))
    if not results:
        return {"text": ""}
    item = results[0]
    # Keep the model's own alignment and units with its final transcript.
    fields = {"text": item["text"]}
    if "timestamp" in item:
        fields["timestamp_ms"] = item["timestamp"]
    if "timestamps" in item:
        fields["timestamps_s"] = item["timestamps"]
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="?", type=Path, help="Short local WAV file")
    parser.add_argument("--model", choices=MODELS, help="Run one model instead of all three")
    args = parser.parse_args()
    audio = args.audio
    if audio is None:
        folder = Path(__file__).resolve().parent
        audio = folder / "sample.wav"
        if not audio.is_file():
            audio = folder.parent / "web-pages/product-site/assets/audio/speech-sample.wav"
    if not audio.is_file():
        parser.error(f"Audio file not found: {audio}")

    for name in ([args.model] if args.model else MODELS):
        print(f"\n{MODELS[name]}", flush=True)
        result = transcribe(name, audio.resolve())
        print(json.dumps(result, ensure_ascii=False), flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
