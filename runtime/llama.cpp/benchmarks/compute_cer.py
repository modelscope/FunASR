#!/usr/bin/env python3
"""Compute micro-CER and optional real-time factor for matching transcripts."""

import argparse
import json
import math
import re
import sys
from pathlib import Path


def normalize_zh(s):
    s = re.sub(r"<\|[^|]*\|>", "", s)
    return re.sub(r"[^\w一-鿿]", "", s).upper()


def edist(r, h):
    """Unit-cost Levenshtein distance using one row for the shorter middle."""
    if r == h:
        return 0
    if len(h) > len(r):
        r, h = h, r

    # Equal prefixes and suffixes need no edits. Do not let the two scans
    # overlap when one transcript is entirely contained in the other.
    start = 0
    while start < len(h) and r[start] == h[start]:
        start += 1
    end_r, end_h = len(r), len(h)
    while end_h > start and r[end_r - 1] == h[end_h - 1]:
        end_r -= 1
        end_h -= 1
    if start == end_h:
        return end_r - start

    h = h[start:end_h]
    d = list(range(len(h) + 1))
    for i in range(1, end_r - start + 1):
        ref_char = r[start + i - 1]
        prev = d[0]
        d[0] = i
        for j, hyp_char in enumerate(h, 1):
            cur = d[j]
            d[j] = min(cur + 1, d[j - 1] + 1, prev + (ref_char != hyp_char))
            prev = cur
    return d[-1]


def reference_stem(item):
    identifier = item.get("id", item.get("key"))
    if type(identifier) is int:
        return f"{identifier:03d}"
    # A separate key can name the transcript for a string source ID.
    identifier = item.get("key", identifier)
    if isinstance(identifier, str) and identifier.strip():
        return identifier
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refs", required=True, type=Path, help="JSON list of references")
    parser.add_argument("--hyp_dir", required=True, type=Path, help="Directory of <stem>.txt transcripts")
    parser.add_argument("--time_file", type=Path, help="Optional lines of <stem> <compute_seconds>")
    args = parser.parse_args()
    if not args.hyp_dir.is_dir():
        parser.error(f"Transcript directory not found: {args.hyp_dir}")

    refs = {}
    with args.refs.open(encoding="utf-8") as source:
        for index, item in enumerate(json.load(source), 1):
            stem = reference_stem(item)
            if stem is None:
                parser.error(f"Reference {index} needs an integer or nonempty string id or key")
            if stem in refs:
                parser.error(f"Duplicate reference for {stem}.txt")
            refs[stem] = item
    if not refs:
        parser.error("The reference list is empty")

    transcripts = {
        file.stem: file for file in args.hyp_dir.iterdir()
        if file.suffix == ".txt" and file.stem in refs and file.is_file()
    }
    missing = [stem for stem in refs if stem not in transcripts]
    if not transcripts:
        parser.error(f"No matching transcripts in {args.hyp_dir}. Expected files such as {missing[0]}.txt")
    if missing:
        examples = ", ".join(f"{stem}.txt" for stem in missing[:3])
        print(f"Warning: missing {len(missing)} of {len(refs)} transcripts, including {examples}", file=sys.stderr)

    times = {}
    if args.time_file and args.time_file.is_file():
        with args.time_file.open(encoding="utf-8") as source:
            for line in source:
                fields = line.lstrip().rsplit(maxsplit=1)
                if len(fields) == 2:
                    try:
                        times[fields[0]] = float(fields[1])
                    except ValueError:
                        continue

    errors = characters = 0
    runtime = duration = 0.0
    skipped = 0
    for stem, file in transcripts.items():
        ref = normalize_zh(refs[stem]["ref"])
        hyp = normalize_zh(file.read_text(encoding="utf-8"))
        errors += edist(ref, hyp)
        characters += len(ref)
        if stem in times:
            try:
                seconds = float(refs[stem].get("duration", 0))
            except (TypeError, ValueError, OverflowError):
                skipped += 1
                continue
            elapsed = times[stem]
            if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(elapsed) or elapsed < 0:
                skipped += 1
                continue
            runtime += elapsed
            duration += seconds
    if skipped:
        print(
            f"Warning: RTF excludes {skipped} timed transcript(s) with invalid duration or compute time",
            file=sys.stderr,
        )
    if characters == 0:
        parser.error("Matched transcripts have no reference characters after normalization")

    result = f"files={len(transcripts)}  micro-CER={errors / characters * 100:.2f}%"
    if duration > 0 and runtime > 0:
        result += f"  RTF={runtime / duration:.4f} ({duration / runtime:.1f}x real-time)"
    print(result)


if __name__ == "__main__":
    main()
