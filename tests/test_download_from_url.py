"""URL inputs are stored under the name of the remote file, without the query string.

The signature of a private link can be too long for a file name, and Windows does not
allow the ``?`` in front of it, so ``generate(input=url)`` ended with an OSError.
"""

import os
import tempfile
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from funasr.auto.auto_model import prepare_data_iterator
from funasr.download import file as download_file

SIGNATURE = "?Expires=1766700000&Signature=" + "0a" * 128
MODELSCOPE = "https://www.modelscope.cn/api/v1/models/iic/LCB-NET/repo?Revision=master&FilePath="
TITLE = "第四季度产品规划与市场推广工作会议录音整理以及客户回访总结"  # 261 bytes when encoded


@pytest.fixture
def remote_files(tmp_path, monkeypatch):
    """Answer ``requests.get`` from a dict, so only the complete URL finds its file."""
    files = {}

    def get(url, **kwargs):
        return SimpleNamespace(content=files[url], raise_for_status=lambda: None)

    monkeypatch.setattr(download_file.requests, "get", get)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return files


@pytest.mark.parametrize(
    "url, name",
    [
        pytest.param("https://example.com/a/meeting.wav", "meeting.wav", id="plain"),
        pytest.param("https://example.com/a/meeting.wav" + SIGNATURE, "meeting.wav", id="signed"),
        pytest.param("https://example.com/a/meeting.wav?sign=0a/b=", "meeting.wav", id="slash"),
        pytest.param("https://example.com/a/meeting.wav?sign=a/b", "meeting.wav", id="slash-tail"),
        pytest.param("https://example.com/a/meeting.wav#clip/1", "meeting.wav", id="fragment-path"),
        pytest.param("https://example.com/audio?from=example.com", "audio", id="no-file-field"),
        pytest.param("https://example.com/?file=call.wav&from=site.com", "call.wav", id="referrer"),
        pytest.param("https://example.com/" + "音" * 92 + ".wav", "download.wav", id="long-utf8"),
        pytest.param("https://example.com/" + "a" * 260 + ".scp", "download.scp", id="long-list"),
        pytest.param("https://example.com/a/meeting.wav?raw=true", "meeting.wav", id="flag"),
        pytest.param("https://example.com/a/meeting.wav#t=10", "meeting.wav", id="fragment"),
        pytest.param("https://example.com/a/6f1c2a" + SIGNATURE, "6f1c2a", id="no-extension"),
        pytest.param("https://example.com/a/6f1c2a/" + SIGNATURE, "6f1c2a", id="trailing-slash"),
        pytest.param("https://example.com/" + SIGNATURE, "download", id="no-name"),
        pytest.param(MODELSCOPE + "example/asr_example.wav", "asr_example.wav", id="modelscope"),
        pytest.param(MODELSCOPE + "example%2Focr.txt", "ocr.txt", id="modelscope-sdk"),
        pytest.param("https://example.com/get?path=/a/meeting.wav", "meeting.wav", id="in-query"),
        pytest.param("https://example.com/get?file=a.wav&v=2", "a.wav", id="in-query-first"),
        pytest.param("https://example.com/a.wav?from=example.com", "a.wav", id="domain-in-query"),
        pytest.param("https://example.com/a/" + quote(TITLE) + ".wav", TITLE + ".wav", id="long"),
        pytest.param("https://example.com/" + quote(TITLE[:9]), quote(TITLE[:9]), id="encoded"),
        pytest.param("https://example.com/" + "a" * 250 + "%2F..%2Fb.wav", "b.wav", id="no-parent"),
    ],
)
def test_local_copy_has_the_name_of_the_remote_file(remote_files, url, name):
    remote_files[url] = b"audio"

    path = download_file.download_from_url(url)

    assert os.path.basename(path) == name
    assert os.path.dirname(os.path.dirname(path)) == tempfile.tempdir
    with open(path, "rb") as f:
        assert f.read() == b"audio"


def test_key_of_a_signed_url_is_the_file_name(remote_files):
    url = "https://example.com/a/meeting.wav" + SIGNATURE
    remote_files[url] = b"audio"

    keys, paths = prepare_data_iterator(url)

    assert keys == ["meeting"]
    assert os.path.exists(paths[0])


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/a/wav.scp" + SIGNATURE,
        "https://example.com/download?file=wav.scp",
        "https://example.com/s/x1/download?path=%2F&files=wav.scp",
    ],
)
def test_url_of_a_file_list_is_read_as_a_list(remote_files, url):
    remote_files[url] = b"utt1 a.wav\nutt2 b.wav\n"

    assert prepare_data_iterator(url) == (["utt1", "utt2"], ["a.wav", "b.wav"])
