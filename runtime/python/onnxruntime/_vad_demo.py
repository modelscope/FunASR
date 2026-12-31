"""Input handling for the standalone CPU VAD examples."""

import argparse
from pathlib import Path

import soundfile as sf


def load_inputs():
    parser = argparse.ArgumentParser(description="Detect speech in a mono 16 kHz recording.")
    parser.add_argument("--model-dir", type=Path, help="Local quantized FSMN-VAD directory")
    parser.add_argument("--audio", type=Path, help="Your WAV file (default: the model's sample)")
    args = parser.parse_args()
    files = ["model_quant.onnx", "config.yaml", "am.mvn"]
    if args.audio is None:
        files.append("asr_example.wav")
    folder = args.model_dir
    if folder is None:
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(repo_id="funasr/fsmn-vad-onnx", allow_patterns=files))

    missing = [name for name in files if not (folder / name).is_file()]
    if missing:
        parser.error(f"Missing in {folder}: {', '.join(missing)}")
    audio, rate = sf.read(args.audio or folder / "asr_example.wav", dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not audio.size:
        parser.error("Use a nonempty mono 16 kHz recording.")
    return str(folder), audio
