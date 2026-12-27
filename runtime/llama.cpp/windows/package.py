"""Build the offline Windows x64 ZIP from a compiled launcher and pinned assets."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZIP_STORED, ZipFile, ZipInfo


ENGINE = "funasr-llamacpp-windows-x64.zip"
BINARY = "llama-funasr-sensevoice.exe"
SENSEVOICE = "sensevoice-small-q8.gguf"
VAD = "fsmn-vad.gguf"
ASSETS = {
    ENGINE: (
        "https://github.com/modelscope/FunASR/releases/download/runtime-llamacpp-v0.2.6/" + ENGINE,
        "f6a73a548413ba9fbaf2145263ea66ec53cbdad1fb11790dbeeee493e339492e",
    ),
    SENSEVOICE: (
        "https://huggingface.co/FunAudioLLM/SenseVoiceSmall-GGUF/resolve/"
        "90c1c61912018b70ada0fcc024ea24aca62f2e63/sensevoice-small-q8.gguf",
        "4ae45c94422de949b387e2e0fb10d7e14e4c42c69db30c3444ecc7d4b844b7c5",
    ),
    VAD: (
        "https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF/resolve/"
        "8b7009d408d9cf3b31c1dec25d995b5437660ec9/fsmn-vad.gguf",
        "1270f2559c495f4e7b6e739541151027d360761a3fda43fc147034f5719f5479",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Check the source and cache.")


def prepare(cache):
    """Use a complete verified cache offline. Never replace a mismatched file."""
    cache.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, (url, digest) in ASSETS.items():
        path = cache / name
        if path.exists():
            verify(path, digest)
        else:
            missing.append((path, url, digest))

    for path, url, digest in missing:
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            partial = Path(folder) / path.name
            with urlopen(url, timeout=120) as response, partial.open("wb") as dest:
                shutil.copyfileobj(response, dest, 1024 * 1024)
            verify(partial, digest)
            partial.replace(path)


def member(name):
    # Keep metadata independent of checkout times, host OS and file permissions.
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = ZIP_STORED
    info.create_system = 3
    info.external_attr = (0o100755 if name.endswith(".exe") else 0o100644) << 16
    return info


def build(source, launcher, cache, output):
    runtime = source / "runtime/llama.cpp"
    windows = runtime / "windows"
    texts = (
        windows / "README.md",
        windows / "THIRD_PARTY.txt",
        source / "LICENSE",
        source / "MODEL_LICENSE",
    )
    sample = runtime / "tests/sample.wav"
    for path in (launcher, sample, *texts):
        if not path.is_file():
            raise FileNotFoundError(path)
    inputs = (launcher, sample, *texts, *(cache / name for name in ASSETS))
    if output.resolve() in {path.resolve() for path in inputs}:
        raise ValueError("The output must be separate from the source and cache files.")
    prepare(cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        partial = Path(folder) / output.name
        with ZipFile(partial, "w") as bundle:
            bundle.writestr(member("FunASR.exe"), launcher.read_bytes())
            for path in texts:
                # Normalize Git's CRLF checkouts to the same UTF-8 bytes as LF.
                bundle.writestr(member(path.name), path.read_text(encoding="utf-8"))
            with ZipFile(cache / ENGINE) as engine:
                bundle.writestr(member("assets/" + BINARY), engine.read(BINARY))
            for name in (SENSEVOICE, VAD):
                with (cache / name).open("rb") as src, bundle.open(member("assets/" + name), "w") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
            bundle.writestr(member("assets/sample.wav"), sample.read_bytes())
        partial.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="FunASR repository root")
    parser.add_argument("--launcher", type=Path, required=True, help="Compiled FunASR.exe")
    parser.add_argument("--cache", type=Path, required=True, help="Verified downloads directory")
    parser.add_argument("--output", type=Path, required=True, help="Destination ZIP")
    args = parser.parse_args()
    build(args.source, args.launcher, args.cache, args.output)
    print(f"{sha256(args.output)}  {args.output.name}")
