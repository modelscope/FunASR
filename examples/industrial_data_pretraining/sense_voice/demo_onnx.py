#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
# Copyright FunASR (https://github.com/QwenAudio/SenseVoice). All Rights Reserved.
#  MIT License  (https://opensource.org/licenses/MIT)

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from funasr_onnx import SenseVoiceSmall
from funasr_onnx.utils.postprocess_utils import rich_transcription_postprocess
from modelscope import snapshot_download
from modelscope.hub.file_download import model_file_download


def main() -> None:
    """Run the published quantized graph on the English sample."""
    files = ["model_quant.onnx", "config.yaml", "am.mvn"]
    graph = Path(snapshot_download("iic/SenseVoiceSmall-onnx", allow_patterns=files))
    tokenizer = "chn_jpn_yue_eng_ko_spectok.bpe.model"
    bpe = model_file_download("iic/SenseVoiceSmall", tokenizer)
    audio = model_file_download("iic/SenseVoiceSmall", "example/en.mp3")

    # The wrapper expects the graph and tokenizer together. Leave both hub caches intact.
    with TemporaryDirectory() as folder:
        for name in files:
            copyfile(graph / name, Path(folder) / name)
        copyfile(bpe, Path(folder) / tokenizer)
        model = SenseVoiceSmall(folder, quantize=True)
        result = model([audio], language="auto", textnorm="withitn")
        print(rich_transcription_postprocess(result[0]))


if __name__ == "__main__":
    main()
