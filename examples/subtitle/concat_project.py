"""Create a new, editable Concat project from a video and its FunASR subtitles."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory


_SRT_TIME = r"([0-9]{2,}):([0-5][0-9]):([0-5][0-9]),([0-9]{3})"
_SRT_RANGE = re.compile(rf"{_SRT_TIME}[ \t]+-->[ \t]+{_SRT_TIME}")


def _seconds(parts: tuple[str, ...]) -> float:
    hours, minutes, seconds, millis = map(int, parts)
    total = (hours * 60 + minutes) * 60 + seconds
    return (total * 1000 + millis) / 1000


def read_captions(path: Path) -> list[dict]:
    """Read a complete FunASR SRT file for Concat's captions_add."""
    source = path.read_text(encoding="utf-8-sig").strip()
    if not source:
        raise ValueError(f"{path} contains no subtitles")

    captions = []
    for index, block in enumerate(re.split(r"\n(?:[ \t]*\n)+", source), 1):
        cue = f"{path} cue {index}"
        number, _, rest = block.partition("\n")
        timing, _, text = rest.partition("\n")
        if number.strip() != str(index):
            raise ValueError(f"{cue} needs sequence number {index}")
        match = _SRT_RANGE.fullmatch(timing.strip())
        if not match:
            raise ValueError(f"{cue} has invalid timing {timing!r}")
        start = _seconds(match.groups()[:4])
        end = _seconds(match.groups()[4:])
        if end <= start:
            raise ValueError(f"{cue} must end after it starts")
        if not text.strip():
            raise ValueError(f"{cue} has no text")
        if any(_SRT_RANGE.fullmatch(line.strip()) for line in text.split("\n")):
            raise ValueError(f"{cue} needs a blank line before the next subtitle")
        captions.append({"start": start, "end": end, "text": text.strip()})
    return captions


def video_settings(media):
    """Use the source frame size and rate, including fractional frame rates."""
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate:stream_side_data=rotation",
            "-of",
            "json",
            str(media),
        ],
        text=True,
    )
    streams = json.loads(result)["streams"]
    if not streams:
        raise ValueError(f"No video track in {media}")
    stream = streams[0]
    width, height = stream["width"], stream["height"]
    if any(side.get("rotation", 0) % 180 for side in stream.get("side_data_list", [])):
        width, height = height, width
    for field in ("avg_frame_rate", "r_frame_rate"):
        try:
            rate = Fraction(stream.get(field, "0/0"))
        except (ZeroDivisionError, ValueError):
            continue
        if rate > 0:
            break
    else:
        raise ValueError(f"No frame rate in {media}")
    return dict(
        width=width,
        height=height,
        rateNum=rate.numerator,
        rateDen=rate.denominator,
    )


class Concat:
    """Use the local editor's stdio interface. No network listener is needed."""

    def __init__(self, process):
        self.process = process
        self.seq = 0
        self.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "clientInfo": {"name": "funasr-subtitles", "version": "1"},
                "capabilities": {},
            },
        )
        self.send({"method": "notifications/initialized"})

    def send(self, message):
        line = json.dumps({"jsonrpc": "2.0", **message})
        print(line, file=self.process.stdin, flush=True)

    def request(self, method, params):
        self.seq += 1
        self.send({"method": method, "params": params, "id": self.seq})
        for line in self.process.stdout:
            reply = json.loads(line)
            if reply.get("id") != self.seq:
                continue  # progress notification
            if "error" in reply:
                raise RuntimeError(reply["error"]["message"])
            return reply["result"]
        raise RuntimeError(f"Concat closed while handling {method}")

    def call(self, name, /, **args):
        result = self.request("tools/call", {"name": name, "arguments": args})
        if result.get("isError"):
            raise RuntimeError(f"{name} failed: {result['content'][0]['text']}")
        return result.get("structuredContent")


def add_video(editor, media, project, video, captions):
    """Add the clip at zero and the subtitles on a separate lane."""
    path = str(project)
    editor.call("project_create", location=str(project.parent), name=project.name, video=video)
    imported = editor.call("media_import", path=path, file=str(media))
    track = imported["timeline"]["tracks"][-1]
    editor.call("clip_add", path=path, start=0, mediaId=imported["createdId"], trackId=track["id"])
    editor.call("captions_add", path=path, captions=captions)
    editor.call("project_save", path=path)


def create_project(media, project, srt=None, executable="concat"):
    media = media.resolve(strict=True)
    if not media.is_file():
        raise ValueError(f"Expected one video file, got {media}")
    if project.exists() or project.is_symlink():
        raise FileExistsError(f"Choose a new project folder. Already exists: {project}")
    project = project.parent.resolve(strict=True) / project.name
    video = video_settings(media)
    if srt:
        captions = read_captions(srt)
    else:
        with TemporaryDirectory() as scratch:
            subprocess.run(
                [
                    "funasr",
                    str(media),
                    "--model",
                    "sensevoice",
                    "--device",
                    "cpu",
                    "-f",
                    "srt",
                    "-o",
                    scratch,
                ],
                check=True,
            )
            captions = read_captions(Path(scratch) / (media.stem + ".srt"))

    with subprocess.Popen(
        [executable, "--mcp", "headless"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ) as process:
        add_video(Concat(process), media, project, video, captions)
    if process.returncode:
        raise RuntimeError(f"Concat exited with code {process.returncode}")
    print(f"Saved {len(captions)} captions in {project}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("project", type=Path, help="New project folder under your home directory")
    parser.add_argument("--srt", type=Path, help="Reuse a FunASR SRT instead of transcribing")
    parser.add_argument("--concat", default="concat", help="Path to the Concat executable")
    args = parser.parse_args()
    if not shutil.which(args.concat):
        parser.error("Install Concat or pass --concat with the path to its executable.")
    try:
        create_project(args.video, args.project, args.srt, args.concat)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
