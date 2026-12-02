#!/usr/bin/env python3
"""Fun-ASR-Nano Python WebSocket Client.

Supports real-time microphone recording and audio file streaming.

Usage:
    # Microphone mode
    python client_python.py --server ws://localhost:10095 --mic

    # File mode
    python client_python.py --server ws://localhost:10095 --file audio.wav

    # With hotwords
    python client_python.py --server ws://localhost:10095 --file audio.wav --hotwords "张三,李四,北京"

    # Disable speaker diarization display
    python client_python.py --server ws://localhost:10095 --mic --no-spk
"""

import asyncio
import argparse
import json
import math
import sys
import numpy as np

try:
    import websockets
    from websockets.exceptions import ConnectionClosed
except ImportError:
    print("Please install websockets: pip install websockets")
    sys.exit(1)


SAMPLE_RATE = 16000
CHUNK_DURATION_MS = 100
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)

SPK_COLORS = [
    "\033[36m", "\033[35m", "\033[33m", "\033[32m",
    "\033[34m", "\033[91m", "\033[96m", "\033[95m",
]
RESET = "\033[0m"
GRAY = "\033[90m"
GREEN = "\033[92m"


def format_time(ms):
    s = ms / 1000
    return f"{s:.1f}s"


def print_result(data, show_spk=True, *, recording=True):
    """Print ASR result to terminal."""
    sentences = data.get("sentences", [])
    partial = data.get("partial", "")
    partial_start = data.get("partial_start_ms", 0)
    is_final = data.get("is_final", False)

    sys.stdout.write("\033[2J\033[H")

    print(f"{GREEN}Fun-ASR-Nano Streaming ASR{RESET}")
    print(f"{GRAY}{'─' * 60}{RESET}")

    for s in sentences:
        start = s.get("start", s.get("start_ms", 0))
        end = s.get("end", s.get("end_ms", 0))
        spk = s.get("spk", -1)
        text = s["text"]

        time_str = f"{GRAY}[{format_time(start)}-{format_time(end)}]{RESET}"
        spk_str = ""
        if show_spk and spk >= 0:
            color = SPK_COLORS[spk % len(SPK_COLORS)]
            spk_str = f" {color}SPK{spk}{RESET}"

        print(f"  {time_str}{spk_str} {text}")

    if partial:
        print(f"  {GRAY}[{format_time(partial_start)}-...] {partial}{RESET}")

    if is_final:
        print(f"\n{GRAY}{'─' * 60}{RESET}")
        print(f"{GREEN}Done.{RESET} {len(sentences)} sentences")
    else:
        status = "Recording... Press Ctrl+C to stop" if recording else "Processing file..."
        print(f"\n{GRAY}{status}{RESET}")

    sys.stdout.flush()


async def run_mic(args):
    """Stream from microphone."""
    try:
        import sounddevice as sd
    except ImportError:
        print("Please install sounddevice: pip install sounddevice")
        sys.exit(1)

    print(f"Connecting to {args.server}...")
    async with websockets.connect(args.server, ping_interval=None) as ws:
        await ws.send("START")
        resp = await ws.recv()
        event = json.loads(resp)
        if event.get("event") != "started":
            print(f"Unexpected response: {resp}")
            return

        if args.hotwords:
            await ws.send(f"HOTWORDS:{args.hotwords}")
            await ws.recv()

        print("Recording... Press Ctrl+C to stop\n")

        audio_queue = asyncio.Queue()

        def audio_callback(indata, frames, time_info, status):
            audio_queue.put_nowait(indata.copy())

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype='int16',
            blocksize=CHUNK_SAMPLES, callback=audio_callback,
        )

        async def send_audio():
            with stream:
                while True:
                    chunk = await audio_queue.get()
                    await ws.send(chunk.tobytes())

        async def recv_results():
            async for msg in ws:
                data = json.loads(msg)
                if "sentences" in data:
                    print_result(data, show_spk=args.spk)
                if data.get("is_final") or data.get("event") == "stopped":
                    break

        send_task = asyncio.create_task(send_audio())
        recv_task = asyncio.create_task(recv_results())

        try:
            await asyncio.gather(send_task, recv_task)
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            send_task.cancel()
            if ws.open:
                await ws.send("STOP")
                async for msg in ws:
                    data = json.loads(msg)
                    if "sentences" in data:
                        print_result(data, show_spk=args.spk)
                    if data.get("is_final") or data.get("event") == "stopped":
                        break


async def run_file(args):
    """Stream an audio file."""
    try:
        import soundfile as sf
    except ImportError:
        print("Please install soundfile: pip install soundfile")
        sys.exit(1)

    audio, sr = sf.read(args.file)
    if len(audio) == 0:
        raise FileSessionError("input contains no audio frames")
    # soundfile returns (frames, channels), librosa resamples the last axis
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != SAMPLE_RATE:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        except ImportError:
            print(f"Audio is {sr}Hz, need 16kHz. Install librosa: pip install librosa")
            sys.exit(1)
    audio = audio.astype(np.float32)

    duration = len(audio) / SAMPLE_RATE
    print(f"File: {args.file} ({duration:.1f}s)")
    print(f"Connecting to {args.server}...")

    async with websockets.connect(args.server, ping_interval=None) as ws:
        async def expect_event(command, expected):
            await ws.send(command)
            try:
                message = await asyncio.wait_for(ws.recv(), args.response_timeout)
            except asyncio.TimeoutError as exc:
                raise FileSessionError(f"timed out waiting for {expected}") from exc
            if file_response(message).get("event") != expected:
                raise FileSessionError(f"expected {expected} acknowledgement")

        await expect_event("START", "started")
        if args.hotwords:
            await expect_event(f"HOTWORDS:{args.hotwords}", "hotwords_set")

        int16 = (audio * 32768).clip(-32768, 32767).astype(np.int16)

        chunk_size = CHUNK_SAMPLES
        stop_requested = False

        async def send_audio():
            nonlocal stop_requested
            for i in range(0, len(int16), chunk_size):
                chunk = int16[i:i+chunk_size]
                await ws.send(chunk.tobytes())
                await asyncio.sleep(CHUNK_DURATION_MS / 1000 * 0.5)
            stop_requested = True
            await ws.send("STOP")

        async def recv_results():
            async for msg in ws:
                data = file_response(msg)
                if data.get("is_final") is True:
                    if not stop_requested or not isinstance(data.get("sentences"), list):
                        raise FileSessionError("unexpected final result")
                    return data
                if data.get("event") == "stopped":
                    break
                if "is_final" in data and data["is_final"] is not False:
                    raise FileSessionError("invalid is_final flag")
                if "sentences" in data:
                    print_result(data, show_spk=args.spk, recording=False)
            raise FileSessionError("connection ended without a final result")

        sender = asyncio.create_task(send_audio())
        receiver = asyncio.create_task(recv_results())
        try:
            # Detect an early termination while sending, but do not count file
            # upload time against the server's final-response deadline.
            await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
            if receiver.done():
                receiver.result()
            await sender
            try:
                final = await asyncio.wait_for(receiver, args.response_timeout)
            except asyncio.TimeoutError as exc:
                raise FileSessionError("timed out waiting for a final result") from exc
            print_result(final, show_spk=args.spk)
        finally:
            sender.cancel()
            receiver.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)


class FileSessionError(Exception):
    pass


def file_response(message):
    try:
        value = json.loads(message)
    except ValueError as exc:
        raise FileSessionError("invalid JSON response") from exc
    if not isinstance(value, dict):
        raise FileSessionError("expected a JSON object")
    return value


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number of seconds")
    return seconds


def main():
    parser = argparse.ArgumentParser(description="Fun-ASR-Nano Python Client")
    parser.add_argument("--server", type=str, default="ws://localhost:10095")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mic", action="store_true", help="Use microphone input")
    source.add_argument("--file", type=str, help="Audio file to transcribe")
    parser.add_argument("--response-timeout", type=positive_seconds, default=60.0, metavar="SECONDS",
                        help="File mode: wait per acknowledgement and after STOP (default: 60 seconds)")
    parser.add_argument("--hotwords", type=str, default="", help="Hotwords (comma-separated)")
    parser.add_argument("--spk", action="store_true", default=True, help="Show speaker IDs")
    parser.add_argument("--no-spk", dest="spk", action="store_false")
    args = parser.parse_args()

    try:
        if args.mic:
            asyncio.run(run_mic(args))
        else:
            try:
                asyncio.run(run_file(args))
            except ConnectionClosed:
                sys.exit("File session failed: connection closed before completion")
    except FileSessionError as exc:
        sys.exit(f"File session failed: {exc}")
    except KeyboardInterrupt:
        print(f"\n{RESET}Interrupted.")
        if args.file is not None:
            sys.exit(130)


if __name__ == "__main__":
    main()
