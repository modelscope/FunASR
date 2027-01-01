"""Stream a WAV to a running Xinference Nano model and write final SRT to stdout.

Python 3.11+: python -m pip install "websockets>=15"
python xinference_srt.py sample.wav --model-uid nano > captions.srt
"""

import argparse
import asyncio
import json
import os
import sys
import wave
from urllib.parse import quote, urlsplit

from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus, WebSocketException

DEFAULT_ENDPOINT = "http://127.0.0.1:9997"
RATE = 16000
START = {
    "event": "session.start",
    "protocol_version": 1,
    "task": "audio.transcription",
    "input": {"audio": {"encoding": "pcm_s16le", "sample_rate": RATE, "channels": 1}},
    "parameters": {"language": "auto"},
}


class DirectConnect(connect):
    # Never replay the handshake (or its Authorization header) at a redirect.
    def process_redirect(self, exc):
        return exc


def socket_url(endpoint, model_uid):
    url = urlsplit(endpoint)
    if (
        url.scheme not in ("http", "https") or not url.hostname or url.username is not None
        or url.query or url.fragment or "\\" in endpoint or any(c.isspace() for c in endpoint)
    ):
        raise ValueError("Use an HTTP(S) server URL without credentials, query or fragment.")
    if url.scheme == "http" and url.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Use HTTPS outside localhost.")
    if not model_uid.strip() or "/" in model_uid or model_uid in (".", ".."):
        raise ValueError("Pass the UID of a running model.")
    scheme = "wss" if url.scheme == "https" else "ws"
    base = url.path.rstrip("/").removesuffix("/v1")
    return f"{scheme}://{url.netloc}{base}/v1/models/{quote(model_uid, safe='')}/realtime"


def stamp(ms):
    hours, ms = divmod(ms, 3600000)
    minutes, ms = divmod(ms, 60000)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def render_srt(data, duration_ms):
    sentences = data.get("sentences")
    text = data.get("text")
    if (
        data.get("duration_ms") != duration_ms or not isinstance(sentences, list)
        or not isinstance(text, str) or bool(text.strip()) != bool(sentences)
    ):
        raise ValueError("Missing or incomplete final transcript.")
    cues = []
    previous = 0
    for i, sentence in enumerate(sentences, 1):
        start, end, line = sentence["start"], sentence["end"], sentence["text"]
        if (
            type(start) is not int or type(end) is not int or not previous <= start < end <= duration_ms
            or not isinstance(line, str) or not line.strip()
        ):
            raise ValueError("Invalid sentence or timestamp.")
        line = " ".join(line.split())
        cues.append(f"{i}\n{stamp(start)} --> {stamp(end)}\n{line}\n\n")
        previous = end
    return "".join(cues)


async def upload(ws, audio, ending):
    # Send 100 ms packets on the audio clock, including the last short packet.
    clock = asyncio.get_running_loop().time
    started = clock()
    frames = audio.getnframes()
    for offset in range(0, frames, RATE // 10):
        count = min(RATE // 10, frames - offset)
        pcm = audio.readframes(count)
        if len(pcm) != count * 2:
            raise ValueError("Truncated WAV audio.")
        await ws.send(pcm)
        await asyncio.sleep(max(0, started + (offset + count) / RATE - clock()))
    ending.set()
    await ws.send('{"event":"input.end"}')


async def receive(ws, session_id, ending):
    final = None
    seq = 0
    while True:
        event = json.loads(await ws.recv())
        if event["event"] == "error":
            raise ValueError("Xinference reported a transcription error.")
        if event["session_id"] != session_id:
            raise ValueError("Unexpected session ID.")
        if event["event"] == "session.closed":
            if event["reason"] != "completed" or final is None:
                raise ValueError("Session ended without a complete transcript.")
            return final
        seq += 1
        if event["event"] != "output" or event["seq"] != seq or final is not None:
            raise ValueError("Missing or out-of-order output.")
        data = event["data"]
        # Each output is a snapshot. Only the final snapshot contains all cues.
        if data["is_final"] is False:
            continue
        if data["is_final"] is not True or not ending.is_set():
            raise ValueError("Unexpected final transcript.")
        final = data


async def transcribe(wav, model_uid, endpoint=DEFAULT_ENDPOINT):
    uri = socket_url(endpoint, model_uid)
    key = os.getenv("XINFERENCE_API_KEY", "").strip()
    if key and (not key.isascii() or not key.isprintable() or " " in key):
        raise ValueError("Invalid XINFERENCE_API_KEY format.")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with wave.open(os.fspath(wav), "rb") as audio:
        frames = audio.getnframes()
        fmt = audio.getframerate(), audio.getnchannels(), audio.getsampwidth()
        if not frames or fmt != (RATE, 1, 2):
            raise ValueError("Expected a nonempty 16 kHz mono PCM16 WAV.")
        async with DirectConnect(uri, additional_headers=headers, proxy=None, max_size=2**21) as ws:
            await ws.send(json.dumps(START))
            ready = json.loads(await asyncio.wait_for(ws.recv(), 30))
            if (
                ready["event"] != "session.started" or ready["task"] != START["task"]
                or ready["protocol_version"] != 1 or not ready["session_id"]
            ):
                raise ValueError("Check that the Nano model was launched with realtime enabled.")
            # If either side fails, cancel its peer before closing the WAV and socket.
            ending = asyncio.Event()
            sender = asyncio.create_task(upload(ws, audio, ending))
            reader = asyncio.create_task(receive(ws, ready["session_id"], ending))
            try:
                async with asyncio.timeout(frames / RATE + 90):
                    _, data = await asyncio.gather(sender, reader)
            finally:
                sender.cancel()
                reader.cancel()
                await asyncio.gather(sender, reader, return_exceptions=True)
            return render_srt(data, frames * 1000 // RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("--model-uid", required=True)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    args = parser.parse_args()
    try:
        srt = asyncio.run(transcribe(args.wav, args.model_uid, args.endpoint))
    except InvalidStatus as exc:
        parser.exit(1, f"HTTP {exc.response.status_code}. Check endpoint, model UID and access.\n")
    except (WebSocketException, OSError):
        parser.exit(1, "Connection or file failed. Check the WAV, endpoint and running model.\n")
    except (wave.Error, EOFError, KeyError, TypeError, UnicodeError, json.JSONDecodeError):
        parser.exit(1, "Invalid WAV or unexpected realtime response.\n")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    sys.stdout.buffer.write(srt.encode("utf-8"))


if __name__ == "__main__":
    main()
