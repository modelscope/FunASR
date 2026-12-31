"""Local SRT subtitles for yt-dlp. Load with --use-postprocessor FunASR:when=after_move."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from yt_dlp.postprocessor.common import PostProcessor
from yt_dlp.utils import PostProcessingError


class FunASRPP(PostProcessor):
    """Write an SRT next to the final media file, without replacing existing subtitles."""

    def __init__(self, downloader=None, *, model="sensevoice", device="cpu", language=None):
        super().__init__(downloader)
        self.options = [f"--model={model}", f"--device={device}"]
        if language:
            self.options.append(f"--language={language}")

    def run(self, info):
        filename = info.get("filepath")
        if not filename or filename == "-" or not Path(filename).is_file():
            raise PostProcessingError("FunASR needs a downloaded file. Use FunASR:when=after_move.")
        media = Path(filename).absolute()
        if "__files_to_move" in info and info.get("__finaldir"):
            if Path(info["__finaldir"]).absolute() != media.parent:
                raise PostProcessingError("Use FunASR:when=after_move with a separate temporary directory.")
        target = media.with_suffix(".srt")
        if os.path.lexists(target):
            self.to_screen(f"Keeping existing subtitles: {target}")
            return [], info

        cli = shutil.which("funasr")
        if not cli:
            raise PostProcessingError("Install funasr and check that funasr --help works in this terminal.")

        self.to_screen(f"Transcribing {media.name} locally")
        try:
            with tempfile.TemporaryDirectory(prefix="funasr-") as folder:
                # Keep filenames out of the shell and incomplete output away from the video.
                command = [cli, *self.options, "-f", "srt", "-o", folder, "--", str(media)]
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
                captions = (Path(folder) / target.name).read_bytes()
                if not captions.strip():
                    self.report_warning("FunASR returned no subtitles. Check the audio track for speech.")
                    return [], info
                try:
                    output = target.open("xb")
                except FileExistsError:
                    self.to_screen(f"Keeping existing subtitles: {target}")
                    return [], info
                with output:
                    output.write(captions)
        except subprocess.CalledProcessError as exc:
            raise PostProcessingError(f"funasr exited with status {exc.returncode}. Check its messages above.") from exc
        except OSError as exc:
            raise PostProcessingError(f"Could not create subtitles for {media.name}: {exc}") from exc
        self.to_screen(f"Saved subtitles: {target}")
        return [], info
