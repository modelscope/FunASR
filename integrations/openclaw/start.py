"""Start the local CPU transcription server for OpenClaw dictation."""

import runpy
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    if root.name == "openclaw" and root.parent.name == "integrations":
        root = root.parents[1]
    server = root / "runtime/python/websocket/funasr_wss_server.py"
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python start.py")
    if not server.is_file():
        raise SystemExit("Missing WebSocket server. Extract the entire archive first.")
    sys.argv = [
        str(server),
        "--host", "127.0.0.1",
        "--port", "10095",
        "--ngpu", "0",
        "--device", "cpu",
        "--certfile", "",
    ]
    runpy.run_path(str(server), run_name="__main__")


if __name__ == "__main__":
    main()
