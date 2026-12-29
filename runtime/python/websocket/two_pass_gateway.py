"""Read a WAV in real time and emit JSON Lines from the FunASR Python 2pass server."""

import argparse
import asyncio
import json
import sys
import wave
from time import monotonic

import websockets


async def send_pcm(ws, audio, frames):
    start = monotonic()
    for offset in range(0, frames, 960):  # 60 ms of mono PCM16, no WAV header
        count = min(960, frames - offset)
        pcm = audio.readframes(count)
        if len(pcm) != 2 * count:
            raise ValueError("Truncated WAV")
        await ws.send(pcm)
        # Pace against the recording clock so send latency does not accumulate.
        deadline = start + (offset + count) / 16000
        await asyncio.sleep(max(0, deadline - monotonic()))


async def stream(ws, audio, emit, grace=30):
    """One connection, one recording. Replace the row with the same segment ID."""
    if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
        raise ValueError("Expected a mono 16 kHz PCM16 WAV")
    frames = audio.getnframes()
    if not frames:
        raise ValueError("Empty WAV")
    stopped = False

    async def send():
        nonlocal stopped
        config = {
            "mode": "2pass",
            "wav_name": "meeting",
            "is_speaking": True,
            "audio_fs": 16000,
            "wav_format": "pcm",
            "chunk_size": [5, 10, 5],
            "chunk_interval": 10,
            "encoder_chunk_look_back": 4,
            "decoder_chunk_look_back": 0,
        }
        await ws.send(json.dumps(config))
        await send_pcm(ws, audio, frames)
        stopped = True
        await ws.send(json.dumps({"is_speaking": False, "is_end": True}))

    async def receive():
        segment = 1
        preview = ""
        async for raw in ws:
            msg = json.loads(raw)
            if not isinstance(msg, dict) or msg.get("wav_name") != "meeting":
                raise ValueError("Unexpected recording")
            if msg.get("error"):
                raise RuntimeError("Server reported an inference error")
            if msg.get("is_end") is True:
                if (
                    not stopped
                    or preview
                    or msg.get("is_final") is not True
                    or msg.get("mode") != "2pass"
                    or msg.get("text", "") != ""
                ):
                    raise RuntimeError("Invalid end acknowledgement")
                return
            text = msg.get("text")
            if not isinstance(text, str):
                raise ValueError("Expected transcript text")
            if msg.get("mode") == "2pass-online":
                preview += text
                emit({"event": "partial", "segment": segment, "text": preview})
            elif msg.get("mode") == "2pass-offline" and msg.get("is_final") is True:
                keys = ("timestamp", "sentence_info", "spk_name", "spk_score")
                metadata = {k: msg[k] for k in keys if k in msg}
                emit({"event": "segment", "segment": segment, "text": text, **metadata})
                preview = ""
                segment += 1
            else:
                raise ValueError("Unexpected 2pass response")
        raise RuntimeError("Connection closed before the end acknowledgement")

    tasks = [asyncio.create_task(send()), asyncio.create_task(receive())]
    try:
        await asyncio.wait_for(asyncio.gather(*tasks), frames / 16000 + grace)
    except asyncio.TimeoutError as exc:
        raise RuntimeError("Timed out waiting for transcription") from exc
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    emit({"event": "done"})


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("--port", type=int, default=10095)
    args = parser.parse_args()

    def output(event):
        print(json.dumps(event, ensure_ascii=False), flush=True)

    with wave.open(args.wav, "rb") as audio:
        url = f"ws://127.0.0.1:{args.port}"
        async with websockets.connect(url, subprotocols=["binary"]) as ws:
            await stream(ws, audio, output)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (OSError, EOFError, RuntimeError, ValueError, wave.Error, websockets.WebSocketException) as exc:
        sys.exit(f"Incomplete transcription: {exc}")
