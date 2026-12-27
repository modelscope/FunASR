"""Check public release downloads. Only the tag workflow opts in to uploading checksums."""

import argparse
import hashlib
import os
import re
import tempfile
import time
import urllib.request
from pathlib import Path

from update_release_runtime_downloads import (
    EXPECTED_RUNTIME_ASSET_NAMES,
    asset_sha256,
    run_gh,
    run_gh_json,
)


def inventory(repo, ref):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("Invalid repository")
    if ref != "latest" and not re.fullmatch(r"(windows-subtitles-)?v\d+\.\d+\.\d+", ref):
        raise ValueError("Invalid release tag")
    endpoint = "latest" if ref == "latest" else "tags/" + ref
    release = run_gh_json(["api", f"repos/{repo}/releases/{endpoint}"])
    tag = release["tag_name"]
    if release["draft"] or release["prerelease"] or ref not in (tag, "latest"):
        raise RuntimeError(f"Expected a public stable release for {ref}")
    assets = release["assets"]
    files = {}
    for asset in assets:
        name = asset["name"]
        if name in files or asset["state"] != "uploaded" or asset["size"] <= 0:
            raise RuntimeError(f"Invalid or duplicate asset on {tag}")
        files[name] = (asset["size"], asset_sha256(asset))
    if tag.startswith("windows-subtitles-") and ref == tag:
        if set(files) != {"FunASR-windows-x64.zip", "SHA256SUMS"}:
            raise RuntimeError("Incomplete Windows subtitle release")
    else:
        if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
            raise RuntimeError("Expected a Python release")
        stem = "funasr-" + tag[1:]
        packages = {stem + "-py3-none-any.whl", stem + ".tar.gz"}
        runtimes = set(files) - packages - {"SHA256SUMS"}
        # Older runtime releases predate Windows ARM64.
        current = EXPECTED_RUNTIME_ASSET_NAMES
        if not packages <= files.keys() or runtimes not in (
            current, current - {"funasr-llamacpp-windows-arm64.zip"}
        ):
            raise RuntimeError("Incomplete or unexpected Python release assets")
    return tag, files


def verify_bytes(url, name, size, expected):
    for attempt in range(3):
        try:
            digest = hashlib.sha256()
            count = 0
            with urllib.request.urlopen(url, timeout=90) as response:
                if response.status != 200 or not response.geturl().startswith("https://"):
                    raise RuntimeError(f"Expected a complete HTTPS response for {name}")
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    count += len(chunk)
                    if count > size:
                        raise RuntimeError(f"Oversized download for {name}")
                    digest.update(chunk)
            break
        except OSError:
            if attempt == 2:
                raise RuntimeError(f"Download failed for {name}") from None
            time.sleep(2 ** attempt)
    if count != size or digest.hexdigest() != expected:
        raise RuntimeError(f"Size or SHA-256 mismatch for {name}")
    print(f"Verified {name} {count} {expected}", flush=True)


def verify_release(repo, ref, publish=False):
    if publish and not re.fullmatch(r"v\d+\.\d+\.\d+", ref):
        raise ValueError("Checksum uploads require an explicit Python release tag")
    tag, files = inventory(repo, ref)
    print(f"Checking {repo} {tag}", flush=True)
    base = f"https://github.com/{repo}/releases/download/{tag}/"
    payloads = sorted(files.keys() - {"SHA256SUMS"})
    for name in payloads:
        verify_bytes(base + name, name, *files[name])
    sums = "".join(f"{files[name][1]}  {name}\n" for name in payloads).encode("ascii")
    if inventory(repo, tag) != (tag, files):
        raise RuntimeError("Release changed during download")
    if "SHA256SUMS" not in files:
        if not publish:
            print("No SHA256SUMS attached. Verified downloads against GitHub digests.")
            return
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "SHA256SUMS"
            path.write_bytes(sums)
            run_gh(["release", "upload", tag, "--repo", repo, str(path)])
    expected = (len(sums), hashlib.sha256(sums).hexdigest())
    if inventory(repo, tag) != (tag, {**files, "SHA256SUMS": expected}):
        raise RuntimeError("Published SHA256SUMS or release assets differ")
    verify_bytes(base + "SHA256SUMS", "SHA256SUMS", *expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="Python or Windows subtitle release tag, or latest")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "modelscope/FunASR"))
    parser.add_argument("--publish-checksums", action="store_true")
    args = parser.parse_args()
    verify_release(args.repo, args.tag, args.publish_checksums)
