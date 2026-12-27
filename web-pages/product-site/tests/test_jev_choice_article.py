"""The instrument experiment must remain playable and reproducible in both languages."""

import hashlib
import json
import sys
from pathlib import Path

from bs4 import BeautifulSoup
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build import build


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    output = tmp_path_factory.mktemp("jev-choice")
    build(output)
    return output


@pytest.mark.parametrize("prefix", ["", "en/"])
def test_jev_instrument_experiment(site, prefix):
    route = f"/{prefix}blog/jev-instrument-choice.html"
    base = "https://www.funasr.com"
    page = BeautifulSoup((site / route[1:]).read_text(encoding="utf-8"), "html.parser")
    assert page.select_one('link[rel="canonical"]')["href"] == base + route
    metadata = json.loads(page.select_one('script[type="application/ld+json"]').get_text())
    assert metadata["headline"] == page.h1.get_text(strip=True)
    assert metadata["image"] == base + "/img/jev-instrument-choice.png"
    assert (site / "img/jev-instrument-choice.png").is_file()
    clip = page.select_one("article audio[controls][aria-label]")
    assert not clip.has_attr("autoplay")
    wav = site / clip["src"].lstrip("/")
    assert hashlib.sha256(wav.read_bytes()).hexdigest() == (
        "3663e6f8e84efd2f1d2feb0bc5d18cfa2646f0c0feaec2c00833a6eaf71df995"
    )
    assert page.select_one('a[href="https://creativecommons.org/licenses/by/4.0/"]')
    assert page.select_one('a[href$="/examples/choice_candidates.jsonl"]')
    assert page.select_one('a[href="https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-instrument"]')
    assert page.select_one('a[href="https://github.com/QwenAudio/Qwen-Audio-Jev"]')
    assert page.select_one("article details:not([open]) > summary")
    for key, rows in {
        "q1": [("bass", "99.84%"), ("string", "52.63%")],
        "instrument_family": [("bass", "99.83%"), ("guitar", "58.22%")],
    }.items():
        panel = page.select_one(f'details [data-question="{key}"]')
        assert [(el.b.text, el.span.text) for el in panel.select(".winner")] == rows
    assert "--batch examples/choice_candidates.jsonl" in page.select_one("pre").text
    for name in ("blog/", "blog/explanations/", "blog/archive/"):
        html = (site / prefix / name / "index.html").read_text(encoding="utf-8")
        assert len(BeautifulSoup(html, "html.parser").select(f'a[href="{route}"]')) == 1
    assert base + route in (site / "sitemap.xml").read_text()
    search = "search-en.json" if prefix else "search-zh.json"
    assert sum(x["url"] == route for x in json.loads((site / search).read_text(encoding="utf-8"))) == 1
