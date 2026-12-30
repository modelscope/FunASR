"""A loopback transcription channel and WAV client for New API's Realtime relay."""

import argparse
import asyncio
import base64
import hmac
import json
import os
import wave
from contextlib import suppress
from time import monotonic

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, WebSocketException

HOST = "127.0.0.1"
MODEL = "funasr-2pass"
PATH = f"/v1/realtime?model={MODEL}"
RATE = 24000
FRAME = RATE * 2 * 60 // 1000  # One 60 ms FunASR frame, in bytes.
MAX_BYTES = RATE * 2 * 600
TRANSCRIPTION = "conversation.item.input_audio_transcription."
DONE = "funasr.transcription.done"


def message(raw):
    if isinstance(raw, str):
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    raise ValueError("expected a JSON object in a text frame")


async def send(ws, **fields):
    await ws.send(json.dumps(fields, ensure_ascii=False, allow_nan=False))


async def relay(client, backend):
    await send(
        backend,
        mode="2pass",
        wav_name="realtime",
        wav_format="pcm",
        audio_fs=RATE,
        is_speaking=True,
        chunk_size=[5, 10, 5],
        chunk_interval=10,
        encoder_chunk_look_back=4,
        decoder_chunk_look_back=0,
    )
    await send(
        client,
        type="session.created",
        session={"model": MODEL, "input_audio_format": "pcm16", "turn_detection": None},
    )
    committed = False
    has_signal = False

    async def audio():
        nonlocal committed, has_signal
        pending = bytearray()
        total = 0
        while True:
            event = message(await asyncio.wait_for(client.recv(), timeout=30))
            if event.get("type") == "input_audio_buffer.commit" and total:
                if pending:
                    await backend.send(bytes(pending))
                committed = True
                await send(backend, is_speaking=False, is_end=True)
                return
            if event.get("type") != "input_audio_buffer.append":
                raise ValueError("unsupported event or empty commit")
            pcm = base64.b64decode(event.get("audio", ""), validate=True)
            total += len(pcm)
            if not pcm or len(pcm) % 2 or total > MAX_BYTES:
                raise ValueError("invalid PCM length")
            has_signal = has_signal or any(pcm)
            pending.extend(pcm)
            while len(pending) >= FRAME:
                await backend.send(bytes(pending[:FRAME]))
                del pending[:FRAME]

    async def results():
        segment = 1
        draft = False
        while True:
            event = message(await backend.recv())
            if event.get("error"):
                raise ValueError("recognition failed")
            if event.get("is_end") is True:
                if not committed or event.get("is_final") is not True or draft:
                    raise ValueError("incomplete recognition")
                await send(client, type=DONE, segments=segment - 1)
                return
            text = event.get("text")
            if not isinstance(text, str):
                raise ValueError("missing text")
            item = {"item_id": f"segment_{segment}", "content_index": 0}
            if event.get("mode") == "2pass-online":
                # The native offline fallback can return words for pure digital silence.
                if not has_signal:
                    continue
                await send(client, type=TRANSCRIPTION + "delta", delta=text, **item)
                draft = draft or bool(text)
            elif event.get("mode") == "2pass-offline" and event.get("is_final") is True:
                if not has_signal:
                    continue
                fields = ("timestamp", "sentence_info", "spk_name", "spk_score")
                metadata = {key: event[key] for key in fields if key in event}
                await send(
                    client,
                    type=TRANSCRIPTION + "completed",
                    transcript=text,
                    funasr=metadata,
                    **item,
                )
                draft = False
                segment += 1
            else:
                raise ValueError("unexpected backend event")

    sender = asyncio.create_task(audio())
    reader = asyncio.create_task(results())
    try:
        await asyncio.wait([sender, reader], return_when=asyncio.FIRST_COMPLETED)
        if reader.done():
            await reader
        await sender
        await asyncio.wait_for(reader, timeout=60)
    finally:
        sender.cancel()
        reader.cancel()
        await asyncio.gather(sender, reader, return_exceptions=True)


def channel(key, port, backend_port):
    def authenticate(connection, request):
        auth = request.headers.get_all("Authorization")
        if len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), f"Bearer {key}".encode()):
            return connection.respond(401, "Unauthorized\n")
        if request.path != PATH:
            return connection.respond(404, "Unknown model or route\n")

    async def handle(client):
        try:
            async with connect(
                f"ws://{HOST}:{backend_port}",
                subprotocols=["binary"],
                proxy=None,
            ) as backend:
                await asyncio.wait_for(relay(client, backend), timeout=720)
        except (ValueError, TypeError, OSError, WebSocketException):
            with suppress(ConnectionClosed):
                await send(client, type="error", error={"message": "Transcription interrupted"})

    return serve(
        handle,
        HOST,
        port,
        process_request=authenticate,
        origins=[None],
        max_size=65536,
        compression=None,
    )


async def transcribe(ws, wav):
    if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
        raise ValueError("expected mono 24 kHz PCM16 WAV")
    if not 0 < wav.getnframes() * 2 <= MAX_BYTES:
        raise ValueError("expected a non-empty WAV of at most 10 minutes")
    first = message(await asyncio.wait_for(ws.recv(), timeout=30))
    if first.get("type") != "session.created":
        raise ValueError("session not created, check New API access and the selected channel")

    async def upload():
        started = monotonic()
        sent = 0
        while pcm := wav.readframes(RATE * 360 // 1000):
            await send(ws, type="input_audio_buffer.append", audio=base64.b64encode(pcm).decode())
            sent += len(pcm)
            await asyncio.sleep(max(0, started + sent / (2 * RATE) - monotonic()))
        if sent != wav.getnframes() * 2:
            raise ValueError("truncated WAV")
        await send(ws, type="input_audio_buffer.commit")

    async def consume():
        while True:
            event = message(await ws.recv())
            print(json.dumps(event, ensure_ascii=False), flush=True)
            if event.get("type") == DONE:
                return
            if event.get("type") == "error":
                raise ValueError("check the configured channel and the FunASR server")

    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(upload())
        tasks.create_task(consume())


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", help="send a file through New API instead of serving")
    parser.add_argument("--gateway-port", type=int, default=3000)
    parser.add_argument("--channel-port", type=int, default=21095)
    parser.add_argument("--funasr-port", type=int, default=10095)
    args = parser.parse_args()
    name = "NEW_API_KEY" if args.wav else "FUNASR_RELAY_KEY"
    key = os.getenv(name, "").strip()
    if not key:
        parser.error(f"{name} is required")
    if args.wav:
        async with connect(
            f"ws://{HOST}:{args.gateway_port}{PATH}",
            additional_headers={"Authorization": f"Bearer {key}"},
            proxy=None,
        ) as ws:
            with wave.open(args.wav, "rb") as wav:
                await asyncio.wait_for(transcribe(ws, wav), timeout=720)
    else:
        async with channel(key, args.channel_port, args.funasr_port) as server:
            await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
