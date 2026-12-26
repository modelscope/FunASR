from pathlib import Path, PurePosixPath

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_github_pages_moss_source_is_versioned_and_discoverable():
    pages = [
        ROOT / "gh-pages-output" / "moss-transcribe-diarize.html",
        ROOT / "gh-pages-output" / "zh" / "moss-transcribe-diarize.html",
        ROOT / "gh-pages-output" / "model-selection.html",
        ROOT / "gh-pages-output" / "zh" / "model-selection.html",
        ROOT / "gh-pages-output" / "index.html",
        ROOT / "gh-pages-output" / "zh" / "index.html",
    ]
    for page in pages:
        assert page.is_file(), page

    english = (ROOT / "gh-pages-output" / "moss-transcribe-diarize.html").read_text()
    chinese = (ROOT / "gh-pages-output" / "zh" / "moss-transcribe-diarize.html").read_text()
    for page in (english, chinese):
        assert "OpenMOSS-Team/MOSS-Transcribe-Diarize" in page
        assert "OpenMOSS" in page
        assert "third-party" in page or "第三方" in page
        assert "funasr.com" in page
        assert "vLLM" in page
        assert "SGLang" in page

    for page in pages[2:]:
        content = page.read_text()
        assert "moss-transcribe-diarize.html" in content
        assert "MOSS-Transcribe-Diarize" in content

    workflow = (ROOT / ".github/workflows/update-api-docs.yml").read_text()
    # BaseLoader keeps the YAML key "on" as a string.
    push = yaml.load(workflow, Loader=yaml.BaseLoader)["on"]["push"]
    assert "main" in push["branches"]
    assert {"model_zoo/**", "gh-pages-output/**"} <= set(push["paths"])
    for guide in ("moss_transcribe_diarize", "agent_integration"):
        for suffix in ("", "_zh"):
            source = PurePosixPath(f"/docs/{guide}{suffix}.md")
            included = False
            for pattern in push["paths"]:
                # These files sit directly in docs/, so **/ matches zero directories.
                glob = pattern.removeprefix("!").replace("/**/", "/")
                if source.match("/" + glob):
                    included = not pattern.startswith("!")
            assert included, source
