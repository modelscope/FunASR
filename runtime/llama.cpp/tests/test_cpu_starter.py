import math
import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "transcribe.sh"
pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="requires Bash")


def run_starter(tmp_path, audio):
    # Exercise the real script with a local runtime stub and no model downloads.
    script = shutil.copy(SCRIPT, tmp_path)
    binary = tmp_path / "local sensevoice"
    binary.write_text("#!/bin/sh\necho 'usage: test -m sensevoice.gguf' >&2\nexit 1\n")
    binary.chmod(0o700)
    result = subprocess.run(
        ["bash", script, "--offline", "--binary", binary, "--srt", "out.srt", audio],
        cwd=tmp_path,
        env=dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"]),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode != 0
    assert not (tmp_path / "out.srt").exists()
    assert not list((tmp_path / "funasr-cache").glob(".run.*"))
    return result.stderr


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_truncated_m4a_stops_before_model_loading(tmp_path):
    audio = tmp_path / "会议 记录.m4a"
    # Two seconds of a 1 kHz tone. Keep the index at the front so a truncated
    # recording still yields a playable prefix, just like an interrupted copy.
    cycle = [int(16000 * math.sin(math.tau * i / 16)) for i in range(16)]
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "s16le", "-ar", "16000", "-ac", "1",
            "-i", "pipe:0", "-c:a", "aac", "-movflags", "+faststart", audio,
        ],
        input=struct.pack("<16h", *cycle) * 2000,
        check=True,
        timeout=20,
    )
    assert "Offline mode needs" in run_starter(tmp_path, audio)
    payload = audio.read_bytes()
    audio.write_bytes(payload[: len(payload) // 2])
    assert "Audio decoding failed" in run_starter(tmp_path, audio)


@pytest.mark.parametrize("suffix", [".webm", ".MOV", ".mkv"])
def test_decoder_error_with_zero_exit_status(tmp_path, suffix):
    # Some FFmpeg demuxers report a premature end at error level but exit 0.
    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.write_text("#!/bin/sh\necho 'File ended prematurely' >&2\nexit 0\n")
    ffmpeg.chmod(0o700)
    audio = tmp_path / ("partial" + suffix)
    audio.write_bytes(b"partial")
    assert "Audio decoding failed" in run_starter(tmp_path, audio)


def test_source_sample_and_local_binary(tmp_path):
    script = shutil.copy(SCRIPT, tmp_path)
    samples = tmp_path / "tests"
    samples.mkdir()
    (samples / "sample.wav").write_bytes(b"sample")
    binary = tmp_path / "local build"
    binary.write_text("#!/bin/sh\necho 'usage: test -m sensevoice.gguf' >&2\nexit 1\n")
    binary.chmod(0o700)
    for name, message in (
        ("missing", "Cannot execute local binary"),
        (binary.name, "Offline mode needs sensevoice-small-q8.gguf"),
    ):
        result = subprocess.run(
            ["bash", script, "--offline", "--binary", name],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode != 0
        assert message in result.stderr
    assert not list((tmp_path / "funasr-cache").iterdir())
