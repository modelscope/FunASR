"""Run local dictation or relay a recording through New API."""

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
DICTATION_PATH = "/v1/realtime?intent=transcription"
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


class Turn:
    """Group native VAD segments into one client-controlled transcription item."""

    def __init__(self, client, index):
        self.client = client
        self.item = {"item_id": f"turn_{index}", "content_index": 0}
        self.previous = f"turn_{index - 1}" if index > 1 else None
        self.pending = []
        self.finals = []

    async def commit(self):
        # A client can still clear the buffer until commit. It also has no
        # item to attach previews to until it receives this acknowledgement.
        await send(
            self.client,
            type="input_audio_buffer.committed",
            item_id=self.item["item_id"],
            previous_item_id=self.previous,
        )
        for text in self.pending:
            await send(self.client, type=TRANSCRIPTION + "delta", delta=text, **self.item)
        self.pending = None

    async def preview(self, text):
        if self.pending is None:
            await send(self.client, type=TRANSCRIPTION + "delta", delta=text, **self.item)
        else:
            self.pending.append(text)

    async def finish(self):
        await send(
            self.client,
            type=TRANSCRIPTION + "completed",
            transcript="".join(self.finals),
            **self.item,
        )


async def relay(client, backend, *, turn=None, first=None):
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
    if turn is None:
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
        event = first
        while True:
            if event is None:
                event = message(await asyncio.wait_for(client.recv(), timeout=30))
            if turn is not None and event.get("type") == "input_audio_buffer.clear":
                await send(client, type="input_audio_buffer.cleared")
                return
            if event.get("type") == "input_audio_buffer.commit" and total:
                if pending:
                    await backend.send(bytes(pending))
                if turn is not None:
                    await turn.commit()
                committed = True
                await send(backend, is_speaking=False, is_end=True)
                return
            if event.get("type") != "input_audio_buffer.append":
                raise ValueError("unsupported event or empty commit")
            pcm = base64.b64decode(event.get("audio", ""), validate=True)
            event = None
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
                if turn is None:
                    await send(client, type=DONE, segments=segment - 1)
                else:
                    await turn.finish()
                return
            text = event.get("text")
            if not isinstance(text, str):
                raise ValueError("missing text")
            item = {"item_id": f"segment_{segment}", "content_index": 0}
            if event.get("mode") == "2pass-online":
                # The native offline fallback can return words for pure digital silence.
                if not has_signal:
                    continue
                if turn is None:
                    await send(client, type=TRANSCRIPTION + "delta", delta=text, **item)
                elif text:
                    await turn.preview(text)
                draft = draft or bool(text)
            elif event.get("mode") == "2pass-offline" and event.get("is_final") is True:
                if not has_signal:
                    continue
                if turn is not None:
                    turn.finals.append(text)
                    draft = False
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
        if not committed:  # A cleared turn must never acquire an item ID.
            return False
        if turn is None:
            await asyncio.wait_for(reader, timeout=60)
        else:
            # Don't hold a native recognizer after the caller abandons a turn.
            closed = asyncio.create_task(client.wait_closed())
            try:
                await asyncio.wait([reader, closed], timeout=18, return_when=asyncio.FIRST_COMPLETED)
                if not reader.done():
                    raise asyncio.TimeoutError("transcription interrupted")
                await reader
            finally:
                closed.cancel()
                await asyncio.gather(closed, return_exceptions=True)
        return True
    finally:
        sender.cancel()
        reader.cancel()
        await asyncio.gather(sender, reader, return_exceptions=True)


async def dictation_session(client, open_backend):
    """Accept manual turns from a local client with its own voice detector."""
    config = message(await asyncio.wait_for(client.recv(), timeout=15))
    session = config.get("session")
    if config.get("type") != "session.update" or not isinstance(session, dict):
        raise ValueError("expected session.update")
    audio = session.get("audio")
    settings = audio.get("input") if isinstance(audio, dict) else None
    if session.get("type") != "transcription" or not isinstance(settings, dict):
        raise ValueError("expected transcription audio input")
    transcription = settings.get("transcription")
    if (
        settings.get("format") != {"type": "audio/pcm", "rate": RATE}
        or settings.get("turn_detection", False) is not None
        or not isinstance(transcription, dict)
        or set(settings) - {"format", "transcription", "turn_detection"}
        or transcription.get("model") != MODEL
        or transcription.get("language") not in (None, "", "auto", "zh")
        or set(transcription) - {"model", "language"}
    ):
        raise ValueError("unsupported transcription settings")
    await send(client, type="session.updated", session=session)
    index = 1
    async for raw in client:
        event = message(raw)
        if event.get("type") == "input_audio_buffer.clear":
            await send(client, type="input_audio_buffer.cleared")
        elif event.get("type") == "input_audio_buffer.commit":
            await send(client, type="error", error={"code": "input_audio_buffer_commit_empty"})
        elif event.get("type") == "input_audio_buffer.append":
            # Isolate VAD and punctuation caches, including after a discarded turn.
            async with open_backend() as backend:
                if await relay(client, backend, turn=Turn(client, index), first=event):
                    index += 1
        else:
            raise ValueError("expected audio")


def channel(key, port, backend_port, *, dictation=False):
    def authenticate(connection, request):
        auth = request.headers.get_all("Authorization")
        if len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), f"Bearer {key}".encode()):
            return connection.respond(401, "Unauthorized\n")
        if request.path != (DICTATION_PATH if dictation else PATH):
            return connection.respond(404, "Unknown model or route\n")

    def open_backend():
        return connect(f"ws://{HOST}:{backend_port}", subprotocols=["binary"], proxy=None)

    async def handle(client):
        try:
            if dictation:
                await dictation_session(client, open_backend)
            else:
                async with open_backend() as backend:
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dictation", action="store_true", help="serve local manual transcription turns"
    )
    mode.add_argument("--wav", help="send a file through New API instead of serving")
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
        async with channel(
            key, args.channel_port, args.funasr_port, dictation=args.dictation
        ) as server:
            await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
