"""Detect speech intervals in milliseconds on CPU."""

import numpy as np
import onnxruntime

from funasr_onnx import Fsmn_vad

if __package__:
    from ._vad_demo import load_inputs
else:
    from _vad_demo import load_inputs


def detect(detector, audio):
    # On some CPUs a quantized graph can report speech even on digital silence.
    try:
        if detector(np.zeros(32000, dtype=np.float32)) == [[]]:
            return detector(audio)
    except ValueError as exc:
        if str(exc) != "math domain error":
            raise

    raise RuntimeError(
        f"Quantized VAD failed with ONNX Runtime {onnxruntime.__version__}. "
        "Upgrade the CPU runtime with 'python -m pip install -U onnxruntime' "
        "and rerun the example."
    )


def main():
    folder, audio = load_inputs()
    detector = Fsmn_vad(folder, quantize=True)
    print(detect(detector, audio))


if __name__ == "__main__":
    main()
