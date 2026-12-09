"""Attach the root wheel and sdist without ever replacing published assets."""

import argparse
import hashlib
import os
import re
from pathlib import Path

from update_release_runtime_downloads import asset_sha256, load_release, run_gh


def upload_packages(repository: str, tag: str, dist: Path) -> None:
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ValueError(f"Expected a version tag, got {tag!r}")
    stem = "funasr-" + tag[1:]
    packages = [dist / (stem + suffix) for suffix in ("-py3-none-any.whl", ".tar.gz")]
    if set(dist.glob("*.whl")) | set(dist.glob("*.tar.gz")) != set(packages):
        raise RuntimeError(f"{dist} must contain exactly the wheel and sdist for {tag}")
    digests = {}
    for path in packages:
        with path.open("rb") as handle:
            digests[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()

    def missing():
        release = load_release(repository, tag)
        if release["tagName"] != tag or not isinstance(release["assets"], list):
            raise RuntimeError(f"Invalid release inventory for {tag}")
        existing = {asset["name"]: asset for asset in release["assets"]}
        for name, digest in digests.items():
            if name in existing and asset_sha256(existing[name]) != digest:
                raise RuntimeError(f"{tag} already has {name} with a different digest")
        return [p for p in packages if p.name not in existing]

    pending = missing()
    if not pending:
        return
    run_gh(["release", "upload", tag, "--repo", repository, *map(str, pending)])
    if missing():
        raise RuntimeError(f"{tag} still has missing Python package assets after upload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "modelscope/FunASR"))
    args = parser.parse_args()
    upload_packages(args.repo, args.tag, args.dist)
