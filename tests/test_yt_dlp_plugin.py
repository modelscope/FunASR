"""Run with python -m pytest tests/test_yt_dlp_plugin.py after installing yt-dlp."""

import importlib.util
from pathlib import Path
import subprocess

import pytest

pytest.importorskip("yt_dlp")
from yt_dlp import YoutubeDL
from yt_dlp.utils import PostProcessingError


ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "integrations/yt-dlp/yt_dlp_plugins/postprocessor/funasr.py"
spec = importlib.util.spec_from_file_location("local_subtitles", PLUGIN)
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)
CAPTION = b"1\n00:00:00,000 --> 00:00:01,000\nHello\n"


@pytest.fixture
def media(tmp_path):
    path = tmp_path / "-test & (中文).mp4"
    path.write_bytes(b"video")
    return path


def test_after_move_uses_final_directory_and_preserves_captions(media, monkeypatch):
    calls = []
    final = media.parent / "output"
    flags = ["--model=fun-asr-nano", "--device=cuda:0", "--language=en"]
    with YoutubeDL({"quiet": True}, auto_init=False) as downloader:
        pp = plugin.FunASRPP(downloader, model="fun-asr-nano", device="cuda:0", language="en")
        downloader.add_post_processor(pp, when="after_move")

        def transcribe(command, *, check, stdout):
            assert check and stdout == subprocess.DEVNULL
            assert command[:6] == ["funasr", *flags, "-f", "srt"]
            assert command[-2:] == ["--", str(final / media.name)]
            assert Path(command[-1]).read_bytes() == b"video"
            folder = Path(command[command.index("-o") + 1])
            calls.append(folder)
            (folder / media.with_suffix(".srt").name).write_bytes(CAPTION)

        monkeypatch.setattr(plugin.shutil, "which", lambda name: name)
        monkeypatch.setattr(plugin.subprocess, "run", transcribe)
        info = downloader.post_process(str(media), {"__finaldir": str(final)})
        target = Path(info["filepath"]).with_suffix(".srt")
        assert target.read_bytes() == CAPTION
        target.write_text("my edits")
        assert pp.run(info) == ([], info)
        assert target.read_text() == "my edits"
        assert len(calls) == 1 and not calls[0].exists()


@pytest.mark.parametrize("case", ["silence", "race", "failed"])
def test_unusable_or_conflicting_output(media, monkeypatch, case):
    target = media.with_suffix(".srt")
    folders = []

    def transcribe(command, **kwargs):
        assert "--model=sensevoice" in command and "--device=cpu" in command
        folder = Path(command[command.index("-o") + 1])
        folders.append(folder)
        (folder / target.name).write_bytes(b"\n" if case == "silence" else CAPTION)
        if case == "failed":
            raise subprocess.CalledProcessError(2, command)
        if case == "race":
            target.write_text("saved during transcription")

    monkeypatch.setattr(plugin.shutil, "which", lambda name: name)
    monkeypatch.setattr(plugin.subprocess, "run", transcribe)
    info = {"filepath": str(media)}
    pp = plugin.FunASRPP()
    if case == "failed":
        with pytest.raises(PostProcessingError, match="status 2"):
            pp.run(info)
    else:
        assert pp.run(info) == ([], info)
    if case == "race":
        assert target.read_text() == "saved during transcription"
    else:
        assert not target.exists()
    assert media.read_bytes() == b"video" and not folders[0].exists()


def test_missing_input_and_cli(media, monkeypatch):
    pp = plugin.FunASRPP()
    with pytest.raises(PostProcessingError, match="downloaded file"):
        pp.run({"filepath": "-"})
    monkeypatch.setattr(plugin.shutil, "which", lambda name: None)
    with pytest.raises(PostProcessingError, match="funasr --help"):
        pp.run({"filepath": str(media)})
