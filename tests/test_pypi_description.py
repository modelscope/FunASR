from email import policy
from email.parser import BytesParser
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import sys
import tarfile
from urllib.parse import urlsplit
from zipfile import ZipFile

from readme_renderer.markdown import render


ROOT = Path(__file__).resolve().parents[1]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and "href" in attrs:
            self.urls.append(attrs["href"])
        if tag == "img" and "src" in attrs:
            self.urls.append(attrs["src"])
        if "id" in attrs:
            self.ids.add(attrs["id"])


def test_pypi_description_survives_sdist_to_wheel(tmp_path):
    subprocess.run([sys.executable, "-m", "build", "--no-isolation", "--outdir", str(tmp_path)],
                   cwd=ROOT, check=True)
    wheel, = tmp_path.glob("*.whl")
    archive, = tmp_path.glob("*.tar.gz")
    with tarfile.open(archive) as tar:
        pkg_info, = [m for m in tar.getmembers() if m.name.count("/") == 1 and m.name.endswith("/PKG-INFO")]
        source = tar.extractfile(pkg_info).read()
    with ZipFile(wheel) as z:
        metadata, = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
        binary = z.read(metadata)
    parser = BytesParser(policy=policy.default)
    sdist, whl = map(parser.parsebytes, (source, binary))
    version = (ROOT / "funasr/version.txt").read_text().strip()
    assert sdist["Version"] == whl["Version"] == version
    assert sdist["Description-Content-Type"] == whl["Description-Content-Type"] == "text/markdown"
    # Core metadata is UTF-8 even without a MIME Content-Type header.
    text = whl.get_payload(decode=True).decode("utf-8")
    assert text == sdist.get_payload(decode=True).decode("utf-8")
    assert "python -m pip install -U funasr" in text.splitlines()
    clip = ROOT / "runtime/llama.cpp/tests/sample.wav"
    digest = sha256(clip.read_bytes()).hexdigest()[:12]
    url = f"https://www.funasr.com/assets/audio/gguf-sample.{digest}.wav"
    assert f"curl -fsSL {url} -o funasr-sample.wav" in text.splitlines()
    assert "funasr funasr-sample.wav --device cpu --model sensevoice" in text.splitlines()
    assert '-F "file=@funasr-sample.wav" -F "model=sensevoice"' in text
    assert "funasr==" not in text
    assert "@VERSION@" not in text and "@DOCS@" not in text
    html = render(text)
    assert html is not None, "Install the Markdown extra of readme-renderer"
    links = Links()
    links.feed(html)
    demo = "https://www.funasr.com/en/models.html#try-online"
    assert demo in links.urls
    for prefix in ("", "en/"):
        assert f"https://www.funasr.com/{prefix}blog/speech-30-days/day-01.html" in links.urls
    for package in (sdist, whl):
        urls = dict(value.split(", ", 1) for value in package.get_all("Project-URL"))
        assert urls["Try online"] == demo
        assert urls["Documentation"] == "https://www.funasr.com/en/docs/"
    base = f"https://github.com/modelscope/FunASR/blob/v{version}/"
    assert base + "examples/qwen_audio_jev/README.md" in links.urls
    assert base + "examples/qwen_audio_jev/README_zh.md" in links.urls
    assert f"https://github.com/modelscope/FunASR/releases/tag/v{version}" in links.urls
    for url in links.urls:
        parsed = urlsplit(url)
        if url.startswith("#"):
            assert parsed.fragment in links.ids, url
            continue
        assert parsed.scheme == "https" and parsed.netloc, url
        if url.startswith(base):
            dest = ROOT / urlsplit(url[len(base):]).path
            assert dest.is_file(), url
            if parsed.fragment:
                target = Links()
                target.feed(render(dest.read_text(encoding="utf-8")))
                assert "user-content-" + parsed.fragment in target.ids or parsed.fragment in target.ids, url
