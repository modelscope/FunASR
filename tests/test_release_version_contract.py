from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROLE_FILES = ("docs/repository_roles.md", "docs/repository_roles_zh.md")

INSTALL_HEADINGS = {
    "README.md": "Installation",
    "README_zh.md": "安装",
    "README_ar.md": "التثبيت",
    "README_ja.md": "インストール",
    "README_ko.md": "설치",
}


def test_release_version_uses_required_carry_rule():
    version = (ROOT / "funasr" / "version.txt").read_text(encoding="utf-8").strip()
    parts = version.split(".")

    assert len(parts) == 3
    assert all(part.isdecimal() for part in parts)
    assert all(0 <= int(part) <= 30 for part in parts)


@pytest.mark.parametrize("name", INSTALL_HEADINGS)
def test_install_section_follows_the_latest_package(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    _, separator, rest = text.partition(f"\n## {INSTALL_HEADINGS[name]}\n")
    assert separator, name
    install = rest.split("\n## ", 1)[0]
    assert "python -m pip install -U funasr" in install.splitlines()
    assert "https://github.com/modelscope/FunASR/releases/latest" in install
    assert not re.search(r"\bfunasr\s*==|/FunASR/releases/tag/v\d", install, re.I)


@pytest.mark.parametrize("name", REPOSITORY_ROLE_FILES)
def test_repository_role_guides_link_the_current_release(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert "https://pypi.org/project/funasr/" in text
    assert "https://github.com/modelscope/FunASR/releases/latest" in text
    assert not re.search(r"\bfunasr\s*==|/FunASR/releases/tag/v\d", text, re.I)


@pytest.mark.parametrize("name", [*INSTALL_HEADINGS, *REPOSITORY_ROLE_FILES])
def test_release_documents_do_not_describe_a_pending_candidate(name):
    text = (ROOT / name).read_text(encoding="utf-8").lower()
    labels = ("release candidate", "发布候选", "リリース候補", "릴리스 후보",
              "not published yet", "尚未正式发布")
    assert not any(label in text for label in labels)
