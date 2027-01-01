"""Keep both editions of the Skydive article tied to the audio and experiment."""
import hashlib
import json
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build import build


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    site = tmp_path_factory.mktemp("skydive")
    build(site)
    return site


@pytest.mark.parametrize("prefix,lang", [("", "zh"), ("en/", "en")])
def test_skydive_replay(output, prefix, lang):
    slug = "skydive-realtime-voice.html"
    route = f"/{prefix}blog/{slug}"
    page = BeautifulSoup((output / route[1:]).read_text(encoding="utf-8"), "html.parser")
    metadata = json.loads(page.select_one('script[type="application/ld+json"]').string)
    assert metadata["headline"] == page.h1.get_text(strip=True)
    assert metadata["inLanguage"] == lang
    assert metadata["url"] == "https://www.funasr.com" + route
    assert (output / "img/skydive-realtime-voice.svg").is_file()
    for section in ["", "explanations/", "archive/"]:
        index = output / (prefix + "blog/" + section + "index.html")
        cards = BeautifulSoup(index.read_text(encoding="utf-8"), "html.parser")
        assert len(cards.select(f'a[href="{route}"]')) == 1
    assert metadata["url"] in (output / "sitemap.xml").read_text()
    entries = json.loads((output / f"search-{lang}.json").read_text(encoding="utf-8"))
    assert sum(x["url"] == route for x in entries) == 1

    clip = page.select_one("article audio[controls][aria-label]")
    assert not clip.has_attr("autoplay")
    wav = (output / clip["src"].lstrip("/")).read_bytes()
    assert hashlib.sha256(wav).hexdigest() == "ea03e1f473ad1618a03da3327a545369cb8f6f06cb0f4115535e5a866167d47e"
    assert [x.get_text(strip=True) for x in page.select(".reads dd")] == [
        "我想问我在滨海新区", "我想问我在滨海新", "我想问我在滨海新区有房",
    ]
    assert len(page.select(".stage input[type=radio]")) == 3
    assert len(page.select(".stage input[checked]")) == 1
    assert len(page.select(".stage .state")) == 3
    assert not page.select("article form, article button, article iframe")
    assert page.select_one('a[href="https://deploymentsafety.openai.com/gpt-6-1-terra/skydive"]')
    assert page.select_one(f'a[href="/{prefix}docs/turn-detection.html"]')
    assert page.select_one(f'a[href="/{prefix}docs/agent-integration.html#openclaw"]')
    assert [s.get_text() for s in page.select(".meter b:last-child")] == ["0.186", "0.998"]

    exercise = page.select_one("details#long-pause")
    assert exercise and "--split-on-silence" in exercise.get_text()
    assert exercise.select_one('a[href="https://github.com/QwenAudio/Fun-ASR/tree/6c7236fa3c590f05789363bc2ec56d06cb9bfa03/examples/transformers#try-it-with-two-public-clips"]')
    samples = {a["download"]: a["href"] for a in exercise.select("a[download]")}
    assert samples["question.wav"] == clip["src"]
    greeting = (output / samples["welcome.wav"].lstrip("/")).read_bytes()
    assert hashlib.sha256(greeting).hexdigest() == "a1bd32dc78493c123f9625a66deee562aed2895f53fbc39f2cca3be7e6f4f20f"
    assert [i["datetime"] for i in exercise.select("time")] == ["PT0S", "PT12S", "PT24S"]
