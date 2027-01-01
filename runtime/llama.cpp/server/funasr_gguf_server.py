#!/usr/bin/env python3
"""OpenAI-compatible HTTP wrapper for FunASR llama.cpp / GGUF binaries.

This server intentionally keeps inference in the existing C++ command-line
tools. It accepts a multipart audio upload, runs the configured GGUF binary, and
returns JSON, timed JSON segments, plain text or the binary’s native SRT subtitles.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from email import policy
from email.parser import BytesParser
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import re
from pathlib import Path
import subprocess
import tempfile
from typing import Iterable, Optional
from urllib.parse import urlparse


@dataclass(frozen=True)
class ServerConfig:
    binary: str
    model: str
    vad: Optional[str] = None
    backend: Optional[str] = None
    extra_args: list[str] = field(default_factory=list)
    work_dir: str = field(default_factory=tempfile.gettempdir)
    timeout: float = 600.0
    model_id: str = "funasr-gguf"


def build_command(config: ServerConfig, audio_path: str) -> list[str]:
    command = [config.binary, "-m", config.model, "-a", audio_path]
    if config.vad:
        command.extend(["--vad", config.vad])
    if config.backend:
        command.extend(["--backend", config.backend])
    command.extend(config.extra_args)
    return command


def extract_transcript(stdout: str) -> str:
    return stdout.strip()


def transcribe_file(config: ServerConfig, audio_path: str) -> str:
    completed = subprocess.run(
        build_command(config, audio_path),
        check=True,
        capture_output=True,
        text=True,
        # The binaries print UTF-8; without this, Windows decodes it with the local code page.
        encoding="utf-8",
        errors="replace",
        timeout=config.timeout,
    )
    return extract_transcript(completed.stdout)


_CUE_TIME = r"([0-9]{2,3}):([0-5][0-9]):([0-5][0-9]),([0-9]{3})"
_CUE_RANGE = re.compile(_CUE_TIME + " --> " + _CUE_TIME)


def _seconds(hours: str, minutes: str, seconds: str, millis: str) -> float:
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) + int(millis) / 1000


def _verbose_transcript(subtitles: str) -> dict:
    """Read the native format_srt_line output without estimating any token times."""
    segments = []
    if subtitles.strip():
        for block in re.split(r"\n{2,}", subtitles.replace("\r\n", "\n").strip()):
            lines = block.split("\n", 2)
            if len(lines) != 3 or not lines[0].isascii() or not lines[0].isdigit():
                raise ValueError("missing subtitle cue")
            timing = _CUE_RANGE.fullmatch(lines[1])
            text = lines[2].strip()
            if not timing or not text:
                raise ValueError("invalid subtitle cue")
            parts = timing.groups()
            start, end = _seconds(*parts[:4]), _seconds(*parts[4:])
            if end <= start or (segments and start < segments[-1]["start"]):
                raise ValueError("invalid subtitle times")
            segments.append({"id": len(segments), "start": start, "end": end, "text": text})

    # Retain native line breaks and keep consecutive utterances distinct.
    return {"text": "\n".join(s["text"] for s in segments), "segments": segments}


def _json_bytes(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _error_payload(message: str) -> bytes:
    return _json_bytes({"error": {"message": message}})


def _parse_transcription(content_type: str, body: bytes) -> tuple[bytes, str, str]:
    message = BytesParser(policy=policy.default).parsebytes(
        (
            f"Content-Type: {content_type}\r\n"
            "MIME-Version: 1.0\r\n"
            "\r\n"
        ).encode("utf-8")
        + body
    )
    if not message.is_multipart():
        raise ValueError("expected multipart/form-data")

    payload = None
    filename = "audio.wav"
    response_format = "json"
    for part in message.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        if name == "file" and payload is None:
            filename = part.get_filename() or filename
            payload = part.get_payload(decode=True)
            if not payload:
                raise ValueError("uploaded file is empty")
        elif name == "response_format":
            value = part.get_payload(decode=True)
            if value not in (b"json", b"text", b"srt", b"verbose_json"):
                raise ValueError("response_format must be json, text, srt or verbose_json")
            response_format = value.decode("ascii")
    if payload is None:
        raise ValueError("missing multipart field: file")
    return payload, filename, response_format


def parse_multipart_file(content_type: str, body: bytes) -> tuple[bytes, str]:
    payload, filename, _ = _parse_transcription(content_type, body)
    return payload, filename


def _suffix_from_filename(filename: str) -> str:
    suffix = Path(filename).suffix
    if not suffix or len(suffix) > 16:
        return ".wav"
    return suffix


class FunASRGGUFHandler(BaseHTTPRequestHandler):
    server_version = "FunASRGGUFServer/0.1"

    def log_message(self, fmt: str, *args) -> None:
        print("%s - - [%s] %s" % (self.address_string(), self.log_date_time_string(), fmt % args))

    @property
    def config(self) -> ServerConfig:
        return self.server.config  # type: ignore[attr-defined]

    def _send_json(self, status: HTTPStatus, payload: bytes) -> None:
        self._send(status, payload, "application/json")

    def _send(self, status: HTTPStatus, payload: bytes, media_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{media_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/v1/models":
            model = {"id": self.config.model_id, "object": "model", "created": 0, "owned_by": "funasr"}
            self._send_json(HTTPStatus.OK, _json_bytes({"object": "list", "data": [model]}))
            return
        if path == "/health":
            self._send_json(HTTPStatus.OK, _json_bytes({"status": "ok"}))
            return
        self._send_json(HTTPStatus.NOT_FOUND, _error_payload("not found"))

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/v1/audio/transcriptions":
            self._send_json(HTTPStatus.NOT_FOUND, _error_payload("not found"))
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            content_type = self.headers.get("Content-Type", "")
            audio_bytes, filename, response_format = _parse_transcription(content_type, self.rfile.read(length))
            config = self.config
            if response_format in ("srt", "verbose_json") and "--srt" not in config.extra_args:
                # Requests run concurrently. Keep the shared server configuration unchanged.
                config = replace(config, extra_args=[*config.extra_args, "--srt"])
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, _error_payload(str(exc)))
            return

        tmp_path = None
        try:
            os.makedirs(self.config.work_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "wb",
                suffix=_suffix_from_filename(filename),
                dir=self.config.work_dir,
                delete=False,
            ) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            transcript = transcribe_file(config, tmp_path)
        except subprocess.CalledProcessError as exc:
            if "read audio failed" in (exc.stderr or "").splitlines():
                self._send_json(HTTPStatus.BAD_REQUEST, _error_payload("cannot decode audio; try WAV, MP3 or FLAC"))
                return
            message = (exc.stderr or "").strip() or (exc.stdout or "").strip() or str(exc)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, _error_payload(message))
            return
        except subprocess.TimeoutExpired:
            self._send_json(HTTPStatus.GATEWAY_TIMEOUT, _error_payload("transcription timed out"))
            return
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, _error_payload(str(exc)))
            return
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except FileNotFoundError:
                    pass

        if response_format == "verbose_json":
            try:
                result = _verbose_transcript(transcript)
            except ValueError:
                self._send_json(HTTPStatus.BAD_GATEWAY, _error_payload("invalid subtitle output from engine"))
                return
            self._send_json(HTTPStatus.OK, _json_bytes(result))
        elif response_format == "srt":
            # extract_transcript strips the final SRT separator. Silence has no cues.
            subtitles = transcript + "\n\n" if transcript else ""
            self._send(HTTPStatus.OK, subtitles.encode("utf-8"), "application/x-subrip")
        elif response_format == "text":
            self._send(HTTPStatus.OK, transcript.encode("utf-8"), "text/plain")
        else:
            self._send_json(HTTPStatus.OK, _json_bytes({"text": transcript}))


class FunASRHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address, handler_class, config: ServerConfig):
        super().__init__(server_address, handler_class)
        self.config = config


def create_server(host: str, port: int, config: ServerConfig) -> FunASRHTTPServer:
    return FunASRHTTPServer((host, port), FunASRGGUFHandler, config)


def _parse_extra_args(values: Optional[Iterable[str]]) -> list[str]:
    args: list[str] = []
    for value in values or []:
        args.extend(value.split())
    return args


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve a FunASR llama.cpp / GGUF binary over HTTP.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--binary", required=True, help="Path to a SenseVoice, Paraformer or Nano GGUF executable.")
    parser.add_argument("--model", required=True, help="Path to the model GGUF passed as -m.")
    parser.add_argument("--model-id", default="funasr-gguf", help="Public model name shown by GET /v1/models.")
    parser.add_argument("--vad", help="Optional FSMN-VAD GGUF passed as --vad.")
    parser.add_argument("--backend", choices=["cpu", "cuda", "vulkan"], help="Optional backend passed as --backend.")
    parser.add_argument("--work-dir", default=tempfile.gettempdir(), help="Directory for temporary uploaded audio files.")
    parser.add_argument("--timeout", type=float, default=600.0, help="Per-request subprocess timeout in seconds.")
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Additional argument(s) forwarded to the GGUF binary. May be repeated.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = ServerConfig(
        binary=args.binary,
        model=args.model,
        model_id=args.model_id,
        vad=args.vad,
        backend=args.backend,
        extra_args=_parse_extra_args(args.extra_arg),
        work_dir=args.work_dir,
        timeout=args.timeout,
    )
    httpd = create_server(args.host, args.port, config)
    print(f"Serving FunASR GGUF transcription on http://{args.host}:{httpd.server_port}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
