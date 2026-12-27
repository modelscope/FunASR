import hashlib
import io
from pathlib import Path

import pytest


TAG = "v1.2.3"
REPO = "modelscope/FunASR"
WIN = "windows-subtitles-v1.0.0"


def asset(name, data):
    return {
        "name": name, "size": len(data), "state": "uploaded",
        "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
    }


@pytest.fixture
def release(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_release_downloads as verifier

    names = verifier.EXPECTED_RUNTIME_ASSET_NAMES | {
        "funasr-1.2.3.tar.gz", "funasr-1.2.3-py3-none-any.whl"
    }
    data = {name: name.encode() for name in names}
    result = {
        "tag_name": TAG, "draft": False, "prerelease": False,
        "assets": [asset(name, contents) for name, contents in data.items()],
    }
    uploads = []

    def publish(args):
        assert args[:-1] == ["release", "upload", TAG, "--repo", REPO]
        assert Path(args[-1]).name == "SHA256SUMS"
        data["SHA256SUMS"] = Path(args[-1]).read_bytes()
        result["assets"].append(asset("SHA256SUMS", data["SHA256SUMS"]))
        uploads.append(data["SHA256SUMS"])

    def download(url, timeout):
        tag = result["tag_name"]
        assert url.startswith(f"https://github.com/{REPO}/releases/download/{tag}/")
        response = io.BytesIO(data[url.rsplit("/", 1)[1]])
        response.status = 200
        response.geturl = lambda: url
        return response

    monkeypatch.setattr(verifier, "run_gh_json", lambda args: result)
    monkeypatch.setattr(verifier, "run_gh", publish)
    monkeypatch.setattr(verifier.urllib.request, "urlopen", download)
    return verifier, data, result, uploads


@pytest.mark.parametrize("legacy", [True, False])
def test_read_only_by_default_and_repeat_upload_is_noop(release, legacy):
    v, data, result, uploads = release
    if legacy:
        result["assets"] = [
            a for a in result["assets"] if a["name"] != "funasr-llamacpp-windows-arm64.zip"
        ]
    expected = "".join(
        f"{a['digest'][7:]}  {a['name']}\n"
        for a in sorted(result["assets"], key=lambda a: a["name"])
    ).encode()
    v.verify_release(REPO, "latest")
    assert not uploads
    v.verify_release(REPO, TAG, publish=True)
    v.verify_release(REPO, TAG, publish=True)
    assert uploads == [expected]


@pytest.mark.parametrize("problem", [
    "draft", "prerelease", "wrong-tag", "duplicate", "missing", "extra", "pending",
    "missing-digest", "truncated", "long", "corrupted", "wrong-sums",
])
def test_reject_invalid_release_without_writing(release, problem):
    v, data, result, uploads = release
    assets = result["assets"]
    name = "funasr-1.2.3.tar.gz"
    if problem in ("draft", "prerelease"):
        result[problem] = True
    elif problem == "wrong-tag":
        result["tag_name"] = "v1.2.4"
    elif problem == "duplicate":
        assets.append(assets[0])
    elif problem == "missing":
        assets.remove(asset(name, data[name]))
    elif problem == "extra":
        assets.append(asset("../other.zip", b"invalid"))
    elif problem == "pending":
        assets[0]["state"] = "starter"
    elif problem == "missing-digest":
        assets[0]["digest"] = None
    elif problem == "truncated":
        data[name] = data[name][1:]
    elif problem == "long":
        data[name] += b"x"
    elif problem == "corrupted":
        data[name] = b"x" * len(data[name])
    else:
        assets.append(asset("SHA256SUMS", b"old"))
    with pytest.raises(RuntimeError):
        v.verify_release(REPO, TAG, publish=True)
    assert not uploads


def test_release_change_blocks_upload(release, monkeypatch):
    v, _, result, uploads = release
    monkeypatch.setattr(v, "verify_bytes", lambda *args: result.update(draft=True))
    with pytest.raises(RuntimeError):
        v.verify_release(REPO, TAG, publish=True)
    assert not uploads


def test_windows_is_read_only_and_requires_checksum(release):
    v, data, result, uploads = release
    name = "FunASR-windows-x64.zip"
    data[name] = b"zip"
    result.update(tag_name=WIN, assets=[asset(name, data[name])])
    with pytest.raises(RuntimeError):
        v.verify_release(REPO, WIN)
    data["SHA256SUMS"] = f"{hashlib.sha256(data[name]).hexdigest()}  {name}\n".encode()
    result["assets"].append(asset("SHA256SUMS", data["SHA256SUMS"]))
    v.verify_release(REPO, WIN)
    for ref in ("latest", WIN, "../other"):
        with pytest.raises(ValueError):
            v.verify_release(REPO, ref, publish=True)
    assert not uploads
