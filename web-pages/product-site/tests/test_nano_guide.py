"""Keep the example, model variant and time units consistent on both Nano pages."""
import ast
import hashlib
import json
from pathlib import Path
import shlex
import sys
import wave

from bs4 import BeautifulSoup
import pytest

SITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SITE))
from build import build

SLUG = "fun-asr-nano-guide"
AUDIO = "assets/audio/speech-sample.wav"


@pytest.fixture(params=["source", "built"], scope="module")
def root(request, tmp_path_factory):
    if request.param == "source":
        return SITE / "legacy"
    output = tmp_path_factory.mktemp("nano-guide")
    build(output)
    return output


@pytest.mark.parametrize("prefix,lang", [("", "zh"), ("en/", "en")])
def test_nano_guide(root, prefix, lang):
    name = f"{prefix}blog/{SLUG}.html"
    html = (root / name).read_bytes()
    page = BeautifulSoup(html, "html.parser")
    article = page.article
    entry = next(item for item in json.loads((SITE / "data/blog.json").read_text())["articles"]
                 if item["slug"] == SLUG)
    assert entry["reviewed"]
    assert entry[lang]["title"] == article.h1.get_text(strip=True)
    assert page.select_one('link[rel="canonical"]')["href"] == "https://www.funasr.com/" + name
    posting = json.loads(page.select_one('script[type="application/ld+json"]').string)
    assert posting["datePublished"] == "2026-06-16"
    assert posting["description"] == entry[lang]["summary"]
    assert entry[lang]["summary"] == page.select_one('meta[name="description"]')["content"]

    sample = article.audio["src"]
    link = article.select_one('a[download="funasr-sample.wav"]')
    assert link["href"] == sample
    assert sample.startswith("/assets/audio/") and not article.audio.has_attr("autoplay")
    audio = SITE / AUDIO
    if root == SITE / "legacy":
        manifest = json.loads((SITE / "content/legacy-manifest.json").read_text())
        assert manifest["files"][name] == hashlib.sha256(html).hexdigest()
        assert sample == "/" + AUDIO
    else:
        assert (root / sample.lstrip("/")).read_bytes() == audio.read_bytes()
    with wave.open(str(audio)) as wav:
        duration = wav.getnframes() / wav.getframerate()
    last = 0
    rows = article.select("#alignment tbody tr")
    assert rows
    for row in rows:
        token, start, end = (td.get_text(strip=True) for td in row.find_all("td"))
        assert token and last <= float(start) < float(end) <= duration
        last = float(end)

    command = article.select_one('pre[data-example="nano-srt"]').get_text()
    assert shlex.split(command) == [
        "funasr", "funasr-sample.wav", "--model", "fun-asr-nano", "--hub", "hf",
        "--device", "cpu", "--language", "中文", "-f", "srt", "-o", "subs",
    ]
    assert "subs/funasr-sample.srt" in article.get_text()
    assert "-->" in article.select_one('pre[data-example="subtitle"]').get_text()
    code = article.select_one('pre[data-example="nano-python"]').get_text()
    ast.parse(code)
    for field in ("timestamps", "token", "start_time", "end_time", "funasr-sample.wav",
                  "FunAudioLLM/Fun-ASR-Nano-2512"):
        assert field in code
    for obsolete in ("remote_code=", "./model.py", "cuda:0", "pip install git+", "vLLM 0.12.0"):
        assert obsolete not in article.get_text()
    assert "CTC" in article.get_text()
    for field in ("ctc_text", "ctc_timestamps"):
        assert article.find("code", string=field)
    assert "达摩院" in article.get_text() and "达博院" in article.get_text()
    assert article.select_one(f'a[href="/{prefix}blog/fun-asr-nano-transformers.html"]')
    assert article.select_one('a[href*="github.com/QwenAudio/Fun-ASR/blob/main/examples/"]')
    for a in article.select('a[href^="#"]'):
        assert len(article.find_all(id=a["href"][1:])) == 1

