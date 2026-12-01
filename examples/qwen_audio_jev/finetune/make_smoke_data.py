"""Generate labelled train/validation manifests and four synthetic tones."""
import argparse
from array import array
import json
import math
from pathlib import Path
import sys
import wave


def generate(directory):
    directory.mkdir(parents=True, exist_ok=False)
    rate = 16000
    groups = {"train": (250, 1250), "validation": (330, 1500)}
    for split, frequencies in groups.items():
        rows = []
        for hz in frequencies:
            key = f"tone-{hz}"
            audio = directory / (key + ".wav")
            pcm = array("h", (round(8192 * math.sin(2 * math.pi * hz * t / rate))
                              for t in range(rate)))
            if sys.byteorder != "little":
                pcm.byteswap()
            with wave.open(str(audio), "wb") as stream:
                stream.setparams((1, 2, rate, 0, "NONE", ""))
                stream.writeframes(pcm.tobytes())
            rows.append({
                "id": key, "split": split, "task_id": "tone_frequency",
                "request": {"task": "choice", "question": "Is audio_0 a low or high tone?",
                            "criteria": {"low": "200 to 400 Hz", "high": "1000 to 1600 Hz"},
                            "audio": [audio.name]},
                "target": "low" if hz < 400 else "high",
                "provenance": {"source": "generated sine wave", "frequency_hz": hz},
            })
        (directory / (split + ".jsonl")).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for WAVs and both manifests")
    generate(parser.parse_args().output)
