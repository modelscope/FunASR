import hashlib
from pathlib import Path

import pytest


TAG = "v1.4.30"
REPO = "modelscope/FunASR"


def asset(path):
    return {"name": path.name, "digest": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import upload_release_packages as uploader

    wheel = tmp_path / "funasr-1.4.30-py3-none-any.whl"
    sdist = tmp_path / "funasr-1.4.30.tar.gz"
    wheel.write_bytes(b"wheel bytes")
    sdist.write_bytes(b"source bytes")
    attached = {"runtime.zip": {"name": "runtime.zip"}}
    writes = []

    def view(repository, tag):
        assert (repository, tag) == (REPO, TAG)
        return {"tagName": tag, "assets": list(attached.values())}

    def upload(args):
        prefix = ["release", "upload", TAG, "--repo", REPO]
        assert args[:len(prefix)] == prefix
        paths = [Path(path) for path in args[len(prefix):]]
        writes.append([path.name for path in paths])
        for path in paths:
            assert path in (wheel, sdist) and path.name not in attached
            attached[path.name] = asset(path)

    monkeypatch.setattr(uploader, "load_release", view)
    monkeypatch.setattr(uploader, "run_gh", upload)
    return uploader, wheel, sdist, attached, writes


@pytest.mark.parametrize("initial", ["empty", "wheel", "sdist", "both"])
def test_only_missing_files_are_written_and_retry_is_read_only(release, initial):
    mod, wheel, sdist, attached, writes = release
    present = {"empty": (), "wheel": (wheel,), "sdist": (sdist,), "both": (wheel, sdist)}[initial]
    attached.update((p.name, asset(p)) for p in present)
    mod.upload_packages(REPO, TAG, wheel.parent)
    mod.upload_packages(REPO, TAG, wheel.parent)
    missing = [p.name for p in (wheel, sdist) if p not in present]
    assert writes == ([missing] if missing else [])
    assert attached["runtime.zip"] == {"name": "runtime.zip"}


@pytest.mark.parametrize("digest", [None, "", "sha256:abc", "sha256:" + "0" * 64])
def test_conflict_on_second_file_prevents_first_upload(release, digest):
    mod, wheel, sdist, attached, writes = release
    attached[sdist.name] = {"name": sdist.name, "digest": digest}
    with pytest.raises(RuntimeError, match=sdist.name):
        mod.upload_packages(REPO, TAG, wheel.parent)
    assert not writes and wheel.name not in attached


@pytest.mark.parametrize("error", ["wrong-tag", "missing", "extra"])
def test_wrong_local_inputs_do_not_upload(release, error):
    mod, wheel, sdist, _, writes = release
    if error == "missing":
        wheel.unlink()
    if error == "extra":
        (wheel.parent / "funasr-1.4.29.tar.gz").write_bytes(b"stale")
    with pytest.raises((ValueError, RuntimeError)):
        mod.upload_packages(REPO, "v1.4.29" if error == "wrong-tag" else TAG, sdist.parent)
    assert not writes


def test_upload_requires_matching_post_upload_inventory(release, monkeypatch):
    mod, wheel, _, _, _ = release
    monkeypatch.setattr(mod, "run_gh", lambda args: None)
    with pytest.raises(RuntimeError, match="missing"):
        mod.upload_packages(REPO, TAG, wheel.parent)
