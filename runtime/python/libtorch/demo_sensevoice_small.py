#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
# Copyright FunASR (https://github.com/QwenAudio/SenseVoice). All Rights Reserved.
#  MIT License  (https://opensource.org/licenses/MIT)

from pathlib import Path

from funasr_torch import SenseVoiceSmall
from funasr_torch.utils.postprocess_utils import rich_transcription_postprocess
from modelscope import snapshot_download


def main() -> None:
    """Export TorchScript on first use and transcribe the English sample on CPU."""
    model_dir = snapshot_download("iic/SenseVoiceSmall")
    audio = str(Path(model_dir) / "example" / "en.mp3")
    model = SenseVoiceSmall(model_dir, device="cpu")
    result = model([audio], language="auto", textnorm="withitn")
    print(rich_transcription_postprocess(result[0]))


if __name__ == "__main__":
    main()
