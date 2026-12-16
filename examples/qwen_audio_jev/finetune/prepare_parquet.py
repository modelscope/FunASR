"""Prepare one labelled Jev split from local Hugging Face Audio Parquet shards."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from prepare_scp import read_request
from train import use_jev_source


def save_audio(value, directory):
    data = value.get("bytes") if isinstance(value, dict) else None
    if not isinstance(data, bytes) or not data:
        raise ValueError("Expected an Audio column with nonempty embedded bytes")
    # Ignore the producer's filename. The pretrained frontend detects the audio format.
    suffix = ".wav" if data.startswith(b"RIFF") and data[8:12] == b"WAVE" else ".audio"
    target = directory / (hashlib.sha256(data).hexdigest() + suffix)
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=directory) as staged:
            staged.write(data)
            staged.flush()
            try:
                os.link(staged.name, target)
                return target
            except FileExistsError:
                pass  # A concurrent writer finished the same recording.
    if target.is_symlink() or not target.is_file() or target.read_bytes() != data:
        raise ValueError(f"Conflicting cached audio: {target}")
    return target


def label_names(schema, column):
    metadata = (schema.metadata or {}).get(b"huggingface", b"{}")
    feature = json.loads(metadata).get("info", {}).get("features", {}).get(column, {})
    if not isinstance(feature, dict) or feature.get("_type") != "ClassLabel":
        return None
    names = feature.get("names")
    if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
        raise ValueError(f"Missing ClassLabel names for {column!r}")
    return names


def decode_label(value, names, column):
    if names is None:
        return value
    if type(value) is not int or not 0 <= value < len(names):
        raise ValueError(f"Invalid ClassLabel index for {column!r}")
    return names[value]


def convert(args):
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ValueError(f"{error}. Install the optional reader: python -m pip install pyarrow==24.0.0") from error
    from qwen_audio_jev.data import validate_target
    from qwen_audio_jev.protocol import normalize_request

    output = args.output
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    template, task = read_request(args.request)
    if template.get("streaming"):
        raise ValueError("The Parquet importer expects one whole-clip target per recording")
    output.parent.mkdir(parents=True, exist_ok=True)
    media = output.with_name(output.name + ".audio")
    if media.is_symlink():
        raise ValueError(f"Audio cache must not be a symbolic link: {media}")
    media.mkdir(exist_ok=True)
    ids = set()
    speaker = getattr(args, "speaker_column", None)
    columns = [args.id_column, args.audio_column, args.target_column]
    if speaker is not None:
        columns.append(speaker)
    columns = list(dict.fromkeys(columns))
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, newline="\n") as staged:
        for path in args.parquet:
            position = 0
            try:
                with pq.ParquetFile(path) as shard:
                    schema = shard.schema_arrow
                    for column in columns:
                        if schema.names.count(column) != 1:
                            raise ValueError(f"Expected one top-level column named {column!r}")
                    names = label_names(schema, args.target_column)
                    speaker_names = label_names(schema, speaker) if speaker is not None else None
                    if names is not None and task != "choice":
                        raise ValueError("Use ClassLabel for Choice or supply a numeric Noul/Score target column")
                    for batch in shard.iter_batches(columns=columns, batch_size=16):
                        for row in batch.to_pylist():
                            position += 1
                            key = row[args.id_column]
                            if type(key) is int:
                                key = str(key)
                            if not isinstance(key, str) or not key.strip() or key in ids:
                                raise ValueError(f"Missing or duplicate recording ID: {key!r}")
                            target = decode_label(row[args.target_column], names, args.target_column)
                            if speaker is not None:
                                speaker_id = decode_label(row[speaker], speaker_names, speaker)
                                if type(speaker_id) not in (str, int) or not str(speaker_id).strip():
                                    raise ValueError(f"Expected a nonempty string or integer speaker ID in {speaker!r}")
                            audio = save_audio(row[args.audio_column], media)
                            request = {**template, "audio": [audio.relative_to(output.parent).as_posix()]}
                            validate_target(normalize_request(request, output.parent), target)
                            record = {"id": key, "split": args.split, "request": request, "target": target}
                            if speaker is not None:
                                record["provenance"] = {"speaker_id": speaker_id}
                            staged.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                            ids.add(key)
            except (OSError, ValueError) as error:
                where = f", row {position}" if position else ""
                raise ValueError(f"{path}{where}: {error}") from error
        if not ids:
            raise ValueError("No recordings in the supplied shards")
        staged.flush()
        os.link(staged.name, output)
    return len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jev-source", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, nargs="+", required=True, help="Local shards of one source split")
    parser.add_argument("--audio-column", default="audio", help="Embedded Audio column (default: audio)")
    parser.add_argument("--id-column", required=True, help="Stable recording ID (string or integer)")
    parser.add_argument("--speaker-column", help="Optional speaker ID column (string, integer or ClassLabel)")
    parser.add_argument("--target-column", required=True, help="ClassLabel, Choice name, or numeric Noul/Score target")
    parser.add_argument("--request", type=Path, required=True, help="Shared request JSON without audio")
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New manifest, with a sibling .audio directory")
    args = parser.parse_args()
    try:
        use_jev_source(args.jev_source, for_training=True)
        count = convert(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {count} {args.split} recordings to {args.output}")


if __name__ == "__main__":
    main()
