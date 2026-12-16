"""Send one approved recording to the local packaged transcription service."""

import argparse
import json
import sys
from pathlib import Path

import httpx
from openai import OpenAI, OpenAIError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="path to an approved speech WAV")
    path = parser.parse_args().wav
    if not path.is_file():
        parser.exit(2, "Expected a readable, regular audio file.\n")
    try:
        audio = path.open("rb")
    except OSError:
        parser.exit(2, "Cannot open audio file.\n")

    with audio, OpenAI(
        base_url="http://127.0.0.1:8000/v1",
        api_key="not-needed",
        timeout=httpx.Timeout(120.0, connect=5.0),
        max_retries=0,
        http_client=httpx.Client(trust_env=False, follow_redirects=False),
    ) as client:
        try:
            raw = client.audio.transcriptions.with_raw_response.create(
                model="sensevoice", file=(path.name, audio, "audio/wav"),
                response_format="json",
            )
        except (OpenAIError, httpx.HTTPError):
            parser.exit(3, "Request failed; processing status may be unknown. Do not resend automatically.\n")
    if raw.status_code != 200:
        parser.exit(3, "Expected HTTP 200. Do not resend automatically.\n")
    media = raw.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media != "application/json":
        parser.exit(4, "Expected an application/json response.\n")
    try:
        body = json.loads(raw.content)
    except (ValueError, UnicodeError):
        parser.exit(4, "Invalid JSON response.\n")
    if not isinstance(body, dict) or not isinstance(body.get("text"), str):
        parser.exit(4, "Expected a JSON object with a string text field.\n")
    text = body["text"]
    if not text.strip():
        parser.exit(5, "Service returned no transcribed text.\n")
    try:
        output = text.encode("utf-8")
    except UnicodeEncodeError:
        parser.exit(4, "Transcript is not valid Unicode text.\n")
    sys.stdout.buffer.write(output + b"\n")


if __name__ == "__main__":
    main()
