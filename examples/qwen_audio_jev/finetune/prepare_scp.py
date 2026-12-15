"""Convert keyed FunASR audio paths and decision targets into one Jev split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlsplit
from urllib.request import urlopen

from dataset import load_rows
from train import use_jev_source


def read_index(path, expected_ids=None):
    entries = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                raise ValueError(f"{path}:{line_number}: expected an ID and a value")
            key, value = fields
            if key in entries:
                raise ValueError(f"{path}:{line_number}: duplicate ID {key!r}")
            entries[key] = value
    if not entries:
        raise ValueError(f"{path}: empty index")
    if expected_ids is not None and expected_ids != entries.keys():
        missing = expected_ids - entries.keys()
        extra = entries.keys() - expected_ids
        raise ValueError(f"{path}: mismatched IDs (first missing: {min(missing, default=None)!r}, "
                         f"first extra: {min(extra, default=None)!r})")
    return entries


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate request field or candidate {key!r}")
        obj[key] = value
    return obj


def read_request(request_file):
    template = json.loads(request_file.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    if not isinstance(template, dict) or "audio" in template:
        raise ValueError("--request expects a Jev request object without the audio field")
    task = template.get("task", template.get("type"))
    if task not in ("choice", "noul", "score"):
        raise ValueError("Request must specify a Choice, Noul, or Score task")
    return template, task


def local_audio(value, index_dir, download_dir):
    if not value.lower().startswith(("http://", "https://")):
        path = (index_dir / Path(value).expanduser()).resolve()
        if not path.is_file():
            raise ValueError(f"Audio file does not exist: {path}")
        return path
    if download_dir is None:
        raise ValueError("Set --download-dir to cache HTTP(S) recordings locally")
    download_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(urlsplit(value).path).suffix
    name = hashlib.sha256(value.encode("utf-8")).hexdigest() + suffix
    target = download_dir / name
    if target.is_file():
        return target
    with tempfile.TemporaryDirectory(dir=download_dir) as scratch:
        staged = Path(scratch) / "audio"
        with urlopen(value, timeout=60) as response, staged.open("wb") as audio:
            shutil.copyfileobj(response, audio)
            size = audio.tell()
            length = response.headers.get("Content-Length")
            if not size or (length is not None and size != int(length)):
                raise ValueError(f"Incomplete recording from {value}")
        try:
            os.link(staged, target)
        except FileExistsError:
            pass  # Another converter finished the same cache entry.
    return target


def relative_audio(path, directory):
    try:
        return os.path.relpath(path.resolve(), directory.resolve())
    except ValueError:  # Windows paths on different drives cannot be relative.
        return str(path.resolve())


def convert(wav_scp, targets, request_file, split, output, download_dir=None, utt2spk=None):
    if not 1 <= len(wav_scp) <= 2:
        raise ValueError("--wav-scp takes one or two indexes in attachment order")
    if utt2spk is not None and len(utt2spk) != len(wav_scp):
        raise ValueError("--utt2spk expects one index per --wav-scp attachment in the same order")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    template, task = read_request(request_file)
    indexes = [read_index(wav_scp[0])]
    keys = indexes[0].keys()
    indexes.extend(read_index(path, keys) for path in wav_scp[1:])
    labels = read_index(targets, keys)
    speakers = []
    for path in utt2spk or ():
        entries = read_index(path, keys)
        for key, value in entries.items():
            if len(value.split()) != 1:
                raise ValueError(f"{path}: expected one speaker ID for {key!r}")
        speakers.append(entries)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                     suffix=".jsonl", delete=False) as stream:
        staged = Path(stream.name)
    try:
        with staged.open("w", encoding="utf-8", newline="\n") as stream:
            for key in keys:
                try:
                    target = labels[key]
                    if template.get("streaming"):
                        target = json.loads(target)
                    elif task != "choice":
                        target = float(target)
                    audio = [relative_audio(local_audio(entries[key], path.parent, download_dir), output.parent)
                             for path, entries in zip(wav_scp, indexes)]
                    record = {"id": key, "split": split, "request": {**template, "audio": audio}, "target": target}
                    if speakers:
                        ids = [index[key] for index in speakers]
                        record["provenance"] = {"speaker_id": ids[0] if len(ids) == 1 else ids}
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                except (ValueError, OSError) as error:
                    raise ValueError(f"ID {key!r}: {error}") from error
        load_rows(staged, split)
        os.link(staged, output)  # Publish only a fully validated manifest; keep an existing result.
    finally:
        staged.unlink(missing_ok=True)
    return len(keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jev-source", required=True, type=Path)
    parser.add_argument("--wav-scp", required=True, type=Path, nargs="+", metavar="INDEX",
                        help="One index per attachment, in request order; each line is ID then path or URL")
    parser.add_argument("--targets", required=True, type=Path, help="ID followed by the decision target")
    parser.add_argument("--utt2spk", type=Path, nargs="+", metavar="INDEX",
                        help="Optional ID-to-speaker index per attachment, in --wav-scp order")
    parser.add_argument("--request", required=True, type=Path, help="Shared JSON request template, omitting audio")
    parser.add_argument("--split", required=True, choices=("train", "validation", "test"))
    parser.add_argument("--output", required=True, type=Path, help="New labelled JSONL file")
    parser.add_argument("--download-dir", type=Path, help="Directory for reusable HTTP(S) audio")
    args = parser.parse_args()
    try:
        use_jev_source(args.jev_source, for_training=True)
        count = convert(args.wav_scp, args.targets, args.request, args.split, args.output,
                        args.download_dir, args.utt2spk)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {count} {args.split} recordings to {args.output}")


if __name__ == "__main__":
    main()
