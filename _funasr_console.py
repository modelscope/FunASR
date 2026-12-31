"""Lightweight help for the installed commands, before SDK model registration."""

import importlib.util
import os
from pathlib import Path
import sys


def _info_only(*options):
    # Explicit import diagnostics should still exercise the full SDK.
    return (
        len(sys.argv) == 2
        and sys.argv[1] in options
        and os.environ.get("FUNASR_STRICT_IMPORT") != "1"
        and os.environ.get("FUNASR_IMPORT_DEBUG") != "1"
    )


def _show_info(relative_path):
    # Load the same standalone parser shipped alongside this entry point.
    # Importing funasr.cli by name would first run funasr/__init__.py.
    source = Path(__file__).resolve().with_name("funasr") / relative_path
    spec = importlib.util.spec_from_file_location("_funasr_parser", source)
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    return parser.main()


def main():
    if _info_only("-h", "--help", "--version"):
        return _show_info("cli.py")

    from funasr.cli import main as transcribe

    return transcribe()


def server():
    if _info_only("-h", "--help"):
        return _show_info("bin/server.py")

    from funasr.bin.server import main as serve

    return serve()
