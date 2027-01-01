"""README entrypoint contracts; parse examples without importing or running models."""

import ast
from pathlib import Path
import re
import subprocess
import unicodedata
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup
from markdown import Markdown
import pytest


ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = {
    "README.md": ("Why FunASR?", "Benchmark", "What's new", "Model Zoo", "offline", "anonymous", "recording"),
    "README_zh.md": ("为什么选 FunASR？", "性能评测", "最新动态", "模型列表", "离线", "匿名", "录音"),
    "README_ja.md": ("なぜFunASRを選ぶのか？", "ベンチマーク", "最新情報", "モデル一覧", "オフライン", "匿名", "録音"),
    "README_ko.md": ("왜 FunASR인가?", "벤치마크", "최신 소식", "모델 목록", "오프라인", "익명", "녹음"),
}


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def fences(text):
    language = None
    lines = []
    for line in text.splitlines():
        if line.startswith("```"):
            if language is None:
                language, lines = line[3:].strip(), []
            else:
                yield language, "\n".join(lines) + "\n"
                language = None
        elif language is not None:
            lines.append(line)
    assert language is None, "Unclosed code fence"


def render(text):
    def slugify(value, separator):
        return re.sub(r"[^\w\- ]", "", value.lower()).replace(" ", separator)

    return BeautifulSoup(Markdown(
        extensions=["extra", "toc"],
        extension_configs={"toc": {"slugify": slugify}},
    ).convert(text), "html.parser")


def section(name, title):
    soup = render(read(name))
    heading = soup.find(re.compile(r"^h[1-6]$"), string=title)
    assert heading is not None, title
    nodes = []
    for node in heading.next_siblings:
        if node.name and re.fullmatch(r"h[1-6]", node.name) and node.name <= heading.name:
            break
        nodes.append(str(node))
    return BeautifulSoup("".join(nodes), "html.parser")


@pytest.mark.parametrize("name", LANGUAGES)
def test_task_table_names_checkpoint_runtime_and_boundaries(name):
    body = section(name, LANGUAGES[name][0])
    table = body.find("table")
    assert table is not None
    assert len(table.select("thead th")) == 4
    assert not any(word in table.get_text() for word in ("Whisper", "Cloud APIs", "$0.006", "¥0.04"))
    for checkpoint in ("SenseVoiceSmall", "Fun-ASR-Nano", "Fun-ASR-MLT-Nano", "Paraformer", "MOSS-Transcribe-Diarize", "llama.cpp"):
        assert checkpoint in table.get_text(), checkpoint
    assert "OpenMOSS" in table.get_text()
    assert "CPU" in table.get_text() and "WebSocket" in table.get_text()
    assert all(len(row.find_all("td")) == 4 for row in table.select("tbody tr"))


@pytest.mark.parametrize(("name", "cpu_scope", "cuda_scope"), [
    ("README.md", "Tiny on CPU", "either model on CUDA"),
    ("README_zh.md", "Tiny 可用 CPU", "两款均支持 CUDA"),
    ("README_ja.md", "CPU は Tiny のみ", "CUDA は両モデル"),
    ("README_ko.md", "CPU는 Tiny만", "CUDA는 두 모델 모두"),
])
def test_jev_selector_distinguishes_native_devices_from_vllm(name, cpu_scope, cuda_scope):
    table = section(name, LANGUAGES[name][0]).find("table")
    row, = [r for r in table.select("tbody tr") if "Qwen-Audio-Jev" in r.get_text()]
    guide = "./examples/qwen_audio_jev/" + ("README_zh.md" if name == "README_zh.md" else "README.md")
    sdk, = row.find_all("a", href=guide)
    label = sdk.get_text(" ", strip=True)
    assert cpu_scope in label and cuda_scope in label
    batch, = row.find_all("a", href=guide + "#jev-vllm")
    assert "vllm" in batch.get_text().lower() and "CPU" not in batch.get_text()


@pytest.mark.parametrize("name", LANGUAGES)
def test_benchmark_links_evidence_instead_of_generalizing_vendor_performance(name):
    body = section(name, LANGUAGES[name][1])
    assert not body.find("table"), "Keep historical numeric tables in their evidence reports"
    links = [a.get("href", "") for a in body.find_all("a")]
    assert any("docs/benchmark/rtf_reproducibility.md" in href for href in links)
    assert any("benchmark.html" in href for href in links)
    assert "Whisper" not in body.get_text(), "Do not promote a cross-hardware comparison into a blanket claim"
    assert not re.search(r"[$¥]\s*0\.\d+", read(name))


@pytest.mark.parametrize("name", LANGUAGES)
def test_first_sensevoice_example_is_cpu_and_prints_real_return_fields(name):
    examples = [code for language, code in fences(read(name))
                if language == "python" and "SenseVoiceSmall" in code]
    assert examples
    tree = ast.parse(examples[0])
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    constructor = next(node for node in calls if isinstance(node.func, ast.Name) and node.func.id == "AutoModel")
    options = {kw.arg: ast.literal_eval(kw.value) for kw in constructor.keywords}
    assert options["device"] == "cpu"
    assert options["vad_model"] == "fsmn-vad" and options["spk_model"] == "cam++"
    generate = next(node for node in calls if isinstance(node.func, ast.Attribute) and node.func.attr == "generate")
    sample = next(ast.literal_eval(kw.value) for kw in generate.keywords if kw.arg == "input")
    assert sample.startswith("https://") and "asr_example_zh.wav" in sample
    assert "asr_example_zh.wav" in read("examples/industrial_data_pretraining/paraformer/demo.py")
    assert any(isinstance(node.func, ast.Name) and node.func.id == "print" for node in calls)
    fields = {node.slice.value for node in ast.walk(tree)
              if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)}
    assert {"sentence_info", "start", "spk", "sentence"} <= fields
    assert "spk_embedding" in read(name), "Explain embeddings separately from pipeline diarization"


@pytest.mark.parametrize("name", LANGUAGES)
def test_model_zoo_retains_third_party_moss_and_recording_scope(name):
    body = section(name, LANGUAGES[name][3])
    moss = next(row for row in body.select("tr") if "MOSS-Transcribe-Diarize" in row.get_text())
    assert "OpenMOSS" in moss.get_text()
    for boundary in LANGUAGES[name][4:]:
        assert boundary in body.get_text().lower(), boundary
    assert any("docs/moss_transcribe_diarize" in a.get("href", "") for a in moss.find_all("a"))
    for row in body.select("tr"):
        if row.find("td") and row.find("td").get_text(strip=True) == "cam++":
            assert "embedding" in row.find_all("td")[1].get_text().lower()


@pytest.mark.parametrize("name", LANGUAGES)
def test_news_highlights_features_and_links_release_history(name):
    body = section(name, LANGUAGES[name][2])
    items = body.select("li")
    assert 1 <= len(items) <= 3
    for item in items:
        # Count visible text, not Markdown bullets: a continuation can hide a changelog.
        assert len(item.get_text(" ", strip=True)) <= 240
    assert not re.search(r"funasr\s*(?:==|v?\d+\.\d+\.\d+)|pip install", body.get_text(" "), re.I)
    assert not any("/releases/tag/" in a["href"] for a in body.select("a[href]"))
    assert any(a.get("href") == "https://github.com/modelscope/FunASR/releases" for a in body.find_all("a"))


@pytest.mark.parametrize("name", LANGUAGES)
def test_jev_and_tiny_are_models_in_the_zoo_not_just_tutorial_links(name):
    rows = section(name, LANGUAGES[name][3]).select("tr")
    for model in ("Qwen-Audio-3.1-Jev", "Qwen-Audio-3.1-Jev-Tiny"):
        row, = [r for r in rows if r.find("td") and r.td.get_text(strip=True) == model]
        cells = row.find_all("td")
        assert len(cells) == 5 and cells[1].get_text(strip=True)
        links = {a["href"] for a in row.select("a[href]")}
        assert f"https://huggingface.co/FunAudioLLM/{model}" in links
        assert f"https://modelscope.cn/models/FunAudioLLM/{model}" in links


@pytest.mark.parametrize(("file", "hub"), [
    ("huggingface_models.md", "https://huggingface.co"),
    ("modelscope_models.md", "https://modelscope.cn/models"),
    ("modelscope_models_zh.md", "https://modelscope.cn/models"),
])
def test_jev_weight_catalogs_list_both_decision_checkpoints(file, hub):
    title = "音频判断" if file.endswith("_zh.md") else "Audio decisions"
    links = {a["href"] for a in section(f"model_zoo/{file}", title).select("a[href]")}
    for name in ("Qwen-Audio-3.1-Jev", "Qwen-Audio-3.1-Jev-Tiny"):
        assert f"{hub}/FunAudioLLM/{name}" in links
    assert any("examples/qwen_audio_jev/" in href for href in links)


@pytest.mark.parametrize("name", LANGUAGES)
def test_python_and_shell_examples_have_valid_syntax_without_execution(name):
    for language, code in fences(read(name)):
        if language == "python":
            compile(code, name, "exec")
        elif language in {"bash", "sh", "shell"}:
            result = subprocess.run(["bash", "-n"], input=code, text=True, capture_output=True)
            assert result.returncode == 0, result.stderr
            for embedded in re.findall(r"<<'PY'\n(.*?)\nPY", code, re.S):
                ast.parse(embedded)


@pytest.mark.parametrize("name", LANGUAGES)
def test_relative_links_and_internal_navigation_resolve(name):
    soup = render(read(name))
    for link in soup.select("a[href]"):
        target = urlsplit(link["href"])
        if target.scheme or target.netloc:
            continue
        resolved = (ROOT / unquote(target.path)).resolve() if target.path else ROOT / name
        assert resolved.is_relative_to(ROOT)
        assert resolved.exists(), (name, link["href"])
        if target.fragment and resolved.suffix == ".md":
            destination = render(resolved.read_text(encoding="utf-8"))
            anchors = {node.get("id") for node in destination.select("[id]")}
            anchors.update(node.get("name") for node in destination.select("a[name]"))
            assert unquote(target.fragment) in anchors, (name, link["href"])


@pytest.mark.parametrize("name", LANGUAGES)
def test_model_zoo_distinguishes_native_transformers_and_toolkit_downloads(name):
    body = section(name, LANGUAGES[name][3])
    rows = {row.find("td").get_text(strip=True): row for row in body.select("tr")
            if row.find("td")}
    links = {link.get_text(strip=True): link.get("href")
             for link in rows["Fun-ASR-Nano"].select("a[href]")}
    assert links.get("HF / Transformers") == "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf"
    assert links.get("HF / FunASR") == "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512"
    assert links.get("GGUF") == "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF"
    mlt_links = {link.get("href") for link in rows["Fun-ASR-MLT-Nano"].select("a[href]")}
    assert "https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512" in mlt_links
    assert "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf" not in mlt_links


def test_speaker_field_explanation_has_implementation_evidence():
    camp = ast.parse(read("funasr/models/campplus/model.py"))
    assert any(isinstance(node, ast.Constant) and node.value == "spk_embedding" for node in ast.walk(camp))
    auto = ast.parse(read("funasr/auto/auto_model.py"))
    strings = {node.value for node in ast.walk(auto) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    assert {"sentence_info", "start", "sentence"} <= strings
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "distribute_spk" for node in ast.walk(auto))
    utility = ast.parse(read("funasr/models/campplus/utils.py"))
    distribute = next(node for node in utility.body if isinstance(node, ast.FunctionDef) and node.name == "distribute_spk")
    assert any(isinstance(node, ast.Constant) and node.value == "spk" for node in ast.walk(distribute))


@pytest.mark.parametrize("name", [*LANGUAGES, "README_ar.md"])
def test_jev_news_opens_the_instrument_example(name):
    # The general demo library contains many unrelated tasks.
    item, = [line for line in read(name).splitlines()
             if line.startswith("- **") and "Qwen-Audio-Jev" in line]
    links = {a["href"] for a in render(item).select("a[href]")}
    prefix = "" if name == "README_zh.md" else "en/"
    guide = "README_zh.md" if name == "README_zh.md" else "README.md"
    assert "https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-instrument" in links
    assert f"https://www.funasr.com/{prefix}blog/jev-instrument-choice.html" in links
    assert "https://github.com/QwenAudio/Qwen-Audio-Jev" in links
    assert f"./examples/qwen_audio_jev/{guide}" in links


@pytest.mark.parametrize("name", [*LANGUAGES, "README_ar.md"])
def test_sensevoice_listening_link_matches_the_example_input(name):
    text = read(name)
    sample = next(code for language, code in fences(text)
                  if language == "python" and "SenseVoiceSmall" in code)
    generate, = [node for node in ast.walk(ast.parse(sample))
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr == "generate"]
    url = next(ast.literal_eval(kw.value) for kw in generate.keywords if kw.arg == "input")
    assert f"]({url})" in text.split(sample, 1)[1].split("### ", 1)[0]


def test_arabic_news_starts_with_arabic_text_for_auto_direction():
    # GitHub sets dir="auto" on the list, overriding its surrounding RTL div.
    news = read("README_ar.md").split("## المستجدات", 1)[1].split("\n## ", 1)[0]
    first = next(line for line in news.splitlines() if line.startswith("- "))
    directions = (unicodedata.bidirectional(c) for c in render(first).get_text())
    assert next(d for d in directions if d in {"L", "R", "AL"}) == "AL"


@pytest.mark.parametrize("name", [*LANGUAGES, "README_ar.md"])
def test_online_examples_and_docs_use_the_readme_language(name):
    prefix = "" if name == "README_zh.md" else "en/"
    site = f"https://www.funasr.com/{prefix}"
    intro = render(read(name).split("## ", 1)[0])
    demo, = intro.find_all("a", href=site + "models.html#try-online")
    assert demo.get_text(strip=True)
    assert intro.find("a", href=site)
    badge = intro.find("img", alt="Docs")
    assert badge.find_parent("a")["href"] == site + "docs/"


@pytest.mark.parametrize(("name", "heading"), [
    ("README.md", "Quick Start"),
    ("README_zh.md", "快速开始"),
    ("README_ja.md", "クイックスタート"),
    ("README_ko.md", "빠른 시작"),
    ("README_ar.md", "البدء السريع"),
])
def test_quickstart_links_to_the_browser_and_windows_downloads(name, heading):
    prefix = "" if name == "README_zh.md" else "en/"
    url = f"https://www.funasr.com/{prefix}deploy/llama-cpp.html#windows-subtitles"
    # Parse just the section so the Arabic README's outer RTL div stays outside.
    body = read(name).split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
    section_body = render(body)
    link, = section_body.find_all("a", href=url)
    assert "SRT" in link.get_text()
    assert "FunASR.exe" in link.find_parent("p").get_text()
    guide = f"https://www.funasr.com/{prefix}docs/sensevoice-offline.html#offline-download"
    offline, = section_body.find_all("a", href=guide)
    assert "SenseVoice" in offline.get_text()
    assert offline.find_parent("p").find("code").get_text() == "index.html"


@pytest.mark.parametrize(("name", "heading", "query"), [
    ("README.md", "Quick Start", ""),
    ("README_zh.md", "快速开始", "?lang=zh"),
])
def test_quickstart_links_to_local_browser_transcription(name, heading, query):
    quickstart = section(name, heading)
    prefix = "" if query else "en/"
    lesson = f"https://www.funasr.com/{prefix}blog/speech-30-days/day-01.html"
    assert quickstart.find("a", href=lesson)
    primary = "https://www.funasr.com/tools/sensevoice/" + query
    assert quickstart.find("a", href=primary)
    url = "https://funaudiollm-sensevoice-web.static.hf.space/" + query
    link, = quickstart.find_all("a", href=url)
    text = link.find_parent("p").get_text(" ", strip=True)
    for detail in ("SenseVoice", "TXT", "SRT", "256 MB"):
        assert detail in text


@pytest.mark.parametrize(("suffix", "pages"), [("", ""), ("_zh", "zh/")])
def test_ollama_dictation_links_use_the_packaged_speech_endpoint(suffix, pages):
    guide = f"docs/agent_integration{suffix}.md"
    readme = render(read(f"README{suffix}.md"))
    hub = BeautifulSoup(read(f"gh-pages-output/{pages}index.html"), "html.parser")
    for source, target in ((readme, f"./{guide}#open-webui"), (hub, "agent.html#open-webui")):
        link, = source.find_all("a", href=target)
        assert "Ollama" in link.get_text() and "Open WebUI" in link.get_text()
    assert render(read(guide)).select_one("h3#open-webui")
    settings = section(guide, "Open WebUI").find("table").get_text(" ", strip=True)
    assert "http://127.0.0.1:8000/v1" in settings
    assert "http://127.0.0.1:8000/v1/" not in settings
    assert "Multipart Upload" in settings and "sensevoice" in settings
