import hydra
import json
import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Optional, Tuple
from urllib.request import urlopen

import soundfile as sf
from modelscope import AutoTokenizer
from tqdm import tqdm
from omegaconf import DictConfig, OmegaConf, ListConfig


class LineProcessor:
    def __init__(self, tokenizer):
        """Initialize LineProcessor.
        
            Args:
                tokenizer: Tokenizer instance for text encoding/decoding.
            """
        self.tokenizer = tokenizer

    def process_line(self, line_pair: Tuple[str, str]) -> Optional[Dict]:
        """Process line.
        
            Args:
                line_pair: TODO.
            """
        line1, line2 = line_pair

        line1, line2 = line1.strip(), line2.strip()
        if not line1 or not line2:
            return None

        parts1, parts2 = line1.split(maxsplit=1), line2.split(maxsplit=1)
        if len(parts1) != 2 or len(parts2) != 2:
            return None

        utt1, utt2 = parts1[0], parts2[0]
        wav_path, text = parts1[1], parts2[1]

        if utt1 != utt2:
            return {"error": f"UTT mismatch: {utt1} vs {utt2}"}

        try:
            if wav_path.lower().startswith(("http://", "https://")):
                with urlopen(wav_path) as response:
                    if response.status != 200:
                        return {"error": f"WAV not found: {wav_path}"}
                    audio_file = BytesIO(response.read())
                info = sf.info(audio_file)
            else:
                if not os.path.exists(wav_path):
                    return {"error": f"WAV not found: {wav_path}"}
                info = sf.info(wav_path)

            # Count complete 25 ms frames at a 10 ms shift in sample units.
            remaining = 1000 * info.frames - 25 * info.samplerate
            speech_length = max(0, 1 + remaining // (10 * info.samplerate))
            data = {
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {
                        "role": "user",
                        "content": f"语音转写：<|startofspeech|>!{wav_path}<|endofspeech|>",
                    },
                    {"role": "assistant", "content": text},
                ],
                "speech_length": speech_length,
                "text_length": len(self.tokenizer.tokenize(text)),
            }
            return {"success": data, "utt": utt1}

        except Exception as e:
            return {"error": f"Error processing {wav_path}: {str(e)}"}


def _read_manifest(path):
    records = {}
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split(maxsplit=1)
            if not fields:
                continue
            if len(fields) != 2:
                raise ValueError(f"{path}:{number}: missing value for {fields[0]!r}")
            utt = fields[0]
            if utt in records:
                raise ValueError(f"{path}:{number}: duplicate utterance ID {utt!r}")
            records[utt] = line
    if not records:
        raise ValueError(f"{path}: no utterances")
    return records


def _pair_lines(scp_file, transcript_file):
    audio = _read_manifest(scp_file)
    text = _read_manifest(transcript_file)
    for records, other, path in ((audio, text, transcript_file), (text, audio, scp_file)):
        for utt in records:
            if utt not in other:
                raise ValueError(f"{path}: missing utterance ID {utt!r}")
    return [(audio[utt], text[utt]) for utt in audio]


@hydra.main(config_name=None, version_base=None)
def main_hydra(cfg: DictConfig):
    """Main hydra.
    
        Args:
            cfg: Configuration overrides.
        """
    def to_plain_list(cfg_item):
        """To plain list.
        
            Args:
                cfg_item: TODO.
            """
        if isinstance(cfg_item, ListConfig):
            return OmegaConf.to_container(cfg_item, resolve=True)
        elif isinstance(cfg_item, DictConfig):
            return {k: to_plain_list(v) for k, v in cfg_item.items()}
        else:
            return cfg_item

    kwargs = to_plain_list(cfg)
    scp_file = kwargs["scp_file"]
    transcript_file = kwargs["transcript_file"]
    max_workers = kwargs.get("max_workers", os.cpu_count())
    jsonl_file = kwargs["jsonl_file"]

    output = Path(jsonl_file)
    if output.resolve() in (Path(scp_file).resolve(), Path(transcript_file).resolve()):
        raise ValueError("jsonl_file must differ from both input files")
    data_pairs = _pair_lines(scp_file, transcript_file)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    processor = LineProcessor(tokenizer)

    processed_count = 0
    failed_count = 0
    error_messages = []

    with TemporaryDirectory(dir=output.parent) as temp_dir:
        staged = Path(temp_dir) / "output.jsonl"
        with staged.open("w", encoding="utf-8") as f_out, tqdm(
            total=len(data_pairs), desc="Processing"
        ) as pbar:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                for result in executor.map(processor.process_line, data_pairs):
                    if result and "success" in result:
                        json.dump(result["success"], f_out, ensure_ascii=False)
                        f_out.write("\n")
                        processed_count += 1
                    else:
                        failed_count += 1
                        error_messages.append((result or {}).get("error", "Invalid record"))
                    pbar.update(1)
                    pbar.set_postfix(
                        {"processed": processed_count, "failed": failed_count}
                    )
        if not failed_count:
            staged.replace(output)

    print(f"\nProcessing completed:")
    print(f"  Total lines: {len(data_pairs)}")
    print(f"  Successfully processed: {processed_count}")
    print(f"  Failed: {failed_count}")

    if error_messages and len(error_messages) <= 10:
        print(f"\nSample errors:")
        for error in error_messages[:10]:
            print(f"  - {error}")
    elif error_messages:
        print(f"\nFirst 10 errors:")
        for error in error_messages[:10]:
            print(f"  - {error}")
        print(f"  ... and {len(error_messages) - 10} more errors")

    if failed_count:
        raise ValueError(f"Conversion failed. {output} was not updated.")


if __name__ == "__main__":
    main_hydra()
