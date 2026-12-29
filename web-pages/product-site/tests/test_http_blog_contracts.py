"""Keep legacy HTTP articles consistent with the maintained packaged API."""

import ast
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import venv
from pathlib import Path
from urllib.parse import unquote, urlsplit

import packaging
import pytest
from bs4 import BeautifulSoup

SITE = Path(__file__).resolve().parents[1]
REPO = SITE.parents[1]
sys.path.insert(0, str(SITE))
from build import build


SLUGS = (
    "self-hosted-openai-whisper-api-alternative.html",
    "self-hosted-deepgram-assemblyai-alternative.html",
)
PAGES = [(prefix, slug) for prefix in ("", "en/") for slug in SLUGS]
NEGATIVE = r"\b(?:no|not|without|unsupported|unimplemented)\b|不|未|没有|缺少"
FORBIDDEN = (
    r"接口完全一致",
    r"\bidentical\s+interface\b",
    r"\binterface\s+(?:is\s+)?identical\b",
    r"(?:只改|只需(?:修改|更改)|仅改|仅需(?:修改|更改)).{0,20}base[_ ]url.{0,15}(?:即可|就能|便可)",
    r"(?:just|only)\s+(?:change|changing)\s+(?:a\s+single\s+|the\s+)?base[_ ]url",
    r"changing\s+(?:only\s+|a\s+single\s+)base[_ ]url",
    r"\beverything\s+else\s*:\s*the\s+client\.audio\.transcriptions\.create.*?same",
    r"其余不变.*?client\.audio\.transcriptions\.create",
    r"(?:usage\s+bills?\s+go(?:es)?\s+to\s+zero|按量账单归零)",
)


@pytest.fixture(scope="module", params=("source", "built"))
def site_tree(request, tmp_path_factory):
    if request.param == "source":
        return SITE / "legacy"
    output = tmp_path_factory.mktemp("http-blog-contracts")
    build(output)
    return output


def read_page(root, prefix, slug):
    return BeautifulSoup((root / prefix / "blog" / slug).read_text(), "html.parser")


def visible_text(node):
    assert node is not None, "Missing visible contract explanation"
    for ancestor in [node, *node.parents]:
        assert not ancestor.has_attr("hidden")
        assert ancestor.get("aria-hidden") != "true"
        assert not re.search(r"display\s*:\s*none|visibility\s*:\s*hidden", ancestor.get("style", ""))
    text = " ".join(node.get_text(" ", strip=True).split())
    assert text, "A data attribute alone is not a contract explanation"
    return text


def startup_commands(soup):
    commands = []
    for pre in soup.select("article pre"):
        source = pre.get_text().replace("\\\n", " ")
        # The operator block contains a Python -c argument quoted across lines.
        fragments = [source] if pre.get("data-command") == "guarded-start" else source.splitlines()
        for line in fragments:
            lexer = shlex.shlex(line, posix=True, punctuation_chars=";&|()")
            lexer.whitespace_split = True
            tokens = list(lexer)
            for index, token in enumerate(tokens):
                if Path(token).name != "funasr-server":
                    continue
                command = []
                for argument in tokens[index:]:
                    if argument and set(argument) <= set(";&|()"):
                        break
                    command.append(argument)
                commands.append((pre, command))
    assert commands, "Retain at least one usable local startup recipe"
    return commands


def assert_loopback(command):
    hosts = []
    for index, argument in enumerate(command):
        if argument == "--host":
            assert index + 1 < len(command), command
            hosts.append(command[index + 1])
        elif argument.startswith("--host="):
            hosts.append(argument.partition("=")[2])
    assert hosts == ["127.0.0.1"], command


def test_startup_parser_handles_a_quoted_program_name():
    soup = BeautifulSoup("""<article><pre>funasr'-server' --host 127.0.0.1</pre></article>""",
                         "html.parser")
    assert startup_commands(soup)[0][1] == ["funasr-server", "--host", "127.0.0.1"]


def prose_and_metadata(soup):
    chunks = [soup.title.get_text() if soup.title else ""]
    chunks.extend(node.get("content", "") for node in soup.select(
        'meta[name="description"], meta[property="og:description"], meta[property="og:title"]'
    ))
    for script in soup.select('script[type="application/ld+json"]'):
        data = json.loads(script.get_text())
        records = data if isinstance(data, list) else [data]
        for record in records:
            chunks.extend(str(record.get(key, "")) for key in ("headline", "description"))
    chunks.append(soup.select_one("article").get_text(" ", strip=True))
    return [" ".join(chunk.split()) for chunk in chunks]


def assert_no_blanket_claims(text):
    for pattern in FORBIDDEN:
        for match in re.finditer(pattern, text, re.I):
            # Explicit rejection of an old claim is not a positive promise.
            before = text[max(0, match.start() - 35):match.start()]
            if re.search(r"(?:not|never)\s+(?:an?\s+)?$|(?:并非|不是|不能|不意味着)\s*$", before, re.I):
                continue
            pytest.fail(f"Unqualified migration claim: {match.group(0)}")


@pytest.mark.parametrize("prefix,slug", PAGES)
def test_all_local_startup_commands_explicitly_bind_loopback(site_tree, prefix, slug):
    soup = read_page(site_tree, prefix, slug)
    for _, command in startup_commands(soup):
        assert_loopback(command)


@pytest.mark.parametrize("prefix,slug", PAGES)
def test_security_boundary_precedes_first_startup(site_tree, prefix, slug):
    soup = read_page(site_tree, prefix, slug)
    warning = soup.select_one('article [data-http-contract="security"]')
    visible_text(warning)
    first_pre = startup_commands(soup)[0][0]
    order = {id(node): index for index, node in enumerate(soup.find_all(True))}
    for risk, concept in (
        ("authentication", r"auth|认证|鉴权"),
        ("upload-limit", r"upload|request.body|上传|请求体"),
        ("backend-bypass", r"bypass|绕过"),
    ):
        item = warning.select_one(f'[data-risk="{risk}"]')
        text = visible_text(item)
        assert re.search(concept, text, re.I), (risk, text)
        assert order[id(item)] < order[id(first_pre)], "Security explanation must precede startup"
        if risk != "backend-bypass":
            assert re.search(NEGATIVE, text, re.I), (risk, text)
            assert re.search(r"built.in|implement|FunASR|内置|实现", text, re.I), text
            if risk == "upload-limit":
                assert re.search(r"limit|cap|上限|限制", text, re.I), text
        else:
            assert re.search(r"backend|back.end|后端", text, re.I), text
            assert re.search(r"gateway|proxy|网关|代理", text, re.I), text


@pytest.mark.parametrize("prefix,slug", PAGES)
def test_links_reach_maintained_same_language_contracts(site_tree, prefix, slug):
    soup = read_page(site_tree, prefix, slug)
    links = soup.select("article a[href]")
    for route in (f"/{prefix}docs/security.html", f"/{prefix}docs/http-server.html"):
        matching = [link for link in links if urlsplit(link["href"]).path == route
                    and not urlsplit(link["href"]).netloc]
        assert matching, route
        for link in matching:
            visible_text(link)
            if site_tree != SITE / "legacy":
                target = BeautifulSoup((site_tree / route.lstrip("/")).read_text(), "html.parser")
                fragment = unquote(urlsplit(link["href"]).fragment)
                if fragment:
                    assert target.find(id=fragment), (route, fragment)
                source = target.select_one("[data-source-link]")
                expected = "SECURITY" if "security.html" in route else "README"
                suffix = "" if prefix else "_zh"
                assert source["href"].endswith(f"/examples/openai_api/{expected}{suffix}.md")


@pytest.mark.parametrize("prefix,slug", PAGES)
def test_migration_claims_are_bounded_in_article_metadata_and_index(site_tree, prefix, slug):
    soup = read_page(site_tree, prefix, slug)
    for text in prose_and_metadata(soup):
        assert_no_blanket_claims(text)
    index = read_page(site_tree, prefix, "index.html")
    if site_tree != SITE / "legacy" and slug == "self-hosted-deepgram-assemblyai-alternative.html":
        assert index.select_one(f'[data-blog-more] a[href="/{prefix}blog/archive/"]')
        assert not index.select(f'a.post-card[href="/{prefix}blog/{slug}"]')
        index = read_page(site_tree, prefix, "archive/index.html")
    cards = index.select(f'a.post-card[href="/{prefix}blog/{slug}"]')
    assert len(cards) == 1
    assert_no_blanket_claims(visible_text(cards[0]))


@pytest.mark.parametrize("prefix,slug", PAGES)
def test_visible_response_format_limits_match_packaged_handler(site_tree, prefix, slug):
    soup = read_page(site_tree, prefix, slug)
    section = soup.select_one('article [data-http-contract="formats"]')
    visible_text(section)
    for name in ("json", "verbose_json", "text", "srt", "vtt"):
        item = section.select_one(f'[data-response-format="{name}"]')
        text = visible_text(item)
        assert re.search(rf"\b{re.escape(name)}\b", text, re.I), text
        if name in ("srt", "vtt"):
            assert re.search(r"unsupported|not\s+(?:currently\s+)?supported|does\s+not\s+(?:produce|support)|不支持|未支持|不提供|不生成", text, re.I), text
        else:
            assert "json" in text.lower(), text
            if name == "text":
                assert re.search(r"string|quoted|字符串|引号", text, re.I), text
            elif name == "verbose_json":
                assert "segments" in text and "duration" in text, text
            else:
                assert "text" in text, text


def shell_argvs(section):
    for pre in section.select("pre"):
        for line in pre.get_text().replace("\\\n", " ").splitlines():
            lexer = shlex.shlex(line, posix=True, punctuation_chars=";&|()")
            lexer.whitespace_split = True
            argv = []
            for token in lexer:
                if token and set(token) <= set(";&|()"):
                    if argv:
                        yield argv
                    argv = []
                else:
                    argv.append(token)
            if argv:
                yield argv


def asserts_installed_funasr_version(source, release):
    tree = ast.parse(source)
    imports = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                imports[name.asname or name.name.split(".")[0]] = (
                    name.name if name.asname else name.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            for name in node.names:
                imports[name.asname or name.name] = f"{node.module}.{name.name}"

    def qualified(node):
        if isinstance(node, ast.Name):
            return imports.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f"{qualified(node.value)}.{node.attr}"
        return ""

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert) or not isinstance(node.test, ast.Compare):
            continue
        comparison = node.test
        if len(comparison.ops) != 1 or not isinstance(comparison.ops[0], ast.Eq):
            continue
        pair = (comparison.left, comparison.comparators[0])
        for call, expected in (pair, pair[::-1]):
            if (isinstance(call, ast.Call)
                    and qualified(call.func) == "importlib.metadata.version"
                    and len(call.args) == 1
                    and isinstance(call.args[0], ast.Constant)
                    and call.args[0].value == "funasr"
                    and isinstance(expected, ast.Constant)
                    and expected.value == release):
                return True
    return False


@pytest.mark.parametrize("prefix,slug", PAGES)
def test_packaged_prerequisites_are_verified_before_startup(site_tree, prefix, slug):
    soup = read_page(site_tree, prefix, slug)
    section = soup.select_one('article [data-http-contract="prerequisites"]')
    text = visible_text(section)
    for concept in (
        r"separate|isolated|dedicated|独立|隔离",
        r"prepared|ready|准备好|已准备|已配置",
        r"torch|PyTorch",
        r"audio|音频",
        r"model|checkpoint|模型|权重",
    ):
        assert re.search(concept, text, re.I), (concept, text)
    assert any(re.search(r"inference|transcription|推理|转写", sentence, re.I)
               and re.search(NEGATIVE, sentence, re.I)
               for sentence in re.split(r"[.!?。！？]\s*", text)), (
        "Explain that package checks do not prove inference"
    )
    assert re.search(r"access|available|可用|访问|获取", text, re.I), text
    order = {id(node): index for index, node in enumerate(soup.find_all(True))}
    first_start = startup_commands(soup)[0][0]
    assert order[id(section)] < order[id(first_start)]
    if slug == SLUGS[0]:
        assert section.select_one('pre[data-command="guarded-start"]') is first_start
        assert "1.4.15" in text
        return  # The executable contract below covers this article's single guarded command.
    for pre in section.select("pre"):
        assert order[id(pre)] < order[id(first_start)]
    release = "1.4.15"
    commands = list(shell_argvs(section))
    python_commands = [args for args in commands if re.fullmatch(
        r"python(?:\d+(?:\.\d+)*)?", Path(args[0]).name
    )]
    assert any(args[1:] == ["-m", "pip", "check"] for args in python_commands)
    checks = [args[2] for args in python_commands if len(args) == 3 and args[1] == "-c"]
    assert any(asserts_installed_funasr_version(code, release) for code in checks), (
        "Check installed distribution metadata against the documented release, not a print or literal"
    )
    assert release in text, text


@pytest.mark.parametrize("prefix", ["", "en/"])
def test_open_webui_local_dictation(site_tree, prefix):
    soup = read_page(site_tree, prefix, SLUGS[0])
    heading = soup.select_one("article h2#open-webui")
    fields = heading.find_next_sibling("ul").get_text(" ", strip=True)
    for value in ("http://127.0.0.1:8000/v1", "sensevoice", "Multipart Upload", "422"):
        assert value in fields
    assert "openai httpx" in soup.article.get_text()
    assert not re.search(r"(?:funasr|openai|httpx)\s*==", soup.article.get_text())


@pytest.fixture(scope="module")
def packaged_env(tmp_path_factory):
    env = tmp_path_factory.mktemp("operator") / "prepared venv"
    venv.EnvBuilder(with_pip=True, symlinks=True).create(env)
    # Expose only the version parser in the isolated fixture, without a network install.
    (env.parent / "packaging").symlink_to(Path(packaging.__file__).parent, target_is_directory=True)
    launcher = env / "bin/funasr-server"
    launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$START_RECORD"\n')
    launcher.chmod(0o700)
    return env


@pytest.mark.parametrize("prefix", ["", "en/"])
@pytest.mark.skipif(os.name != "posix", reason="the server operator recipe requires a POSIX shell")
@pytest.mark.parametrize("case", ["inactive", "missing", "wrong", "optimized-wrong", "broken-dep", "ready", "newer"])
def test_documented_operator_stops_before_launch(site_tree, prefix, case, packaged_env, tmp_path):
    soup = read_page(site_tree, prefix, SLUGS[0])
    starts = soup.select('article pre[data-command="guarded-start"]')
    assert len(starts) == 1
    script = starts[0].get_text()
    # Execute only the reviewed snippet, not arbitrary commands from an edited article.
    assert hashlib.sha256(script.encode()).hexdigest() == (
        "de3f893ab305a58130bf99665661952977fa2bd2c1c98acd45e67ddc1548d3a4"
    )
    record = tmp_path / "started"
    child = {
        "HOME": str(tmp_path), "PATH": str(packaged_env / "bin") + os.pathsep + os.defpath,
        "VIRTUAL_ENV": str(packaged_env), "PYTHONPATH": os.pathsep.join((str(tmp_path), str(packaged_env.parent))),
        "PIP_NO_INDEX": "1", "PIP_CONFIG_FILE": os.devnull, "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "START_RECORD": str(record),
    }
    if case == "inactive":
        del child["VIRTUAL_ENV"]
    if case == "optimized-wrong":
        child["PYTHONOPTIMIZE"] = "1"
    if case != "missing":
        version = "1.4.14" if "wrong" in case else "1.4.15"
        if case == "newer":
            version = "1.4.30"
        dist = tmp_path / f"funasr-{version}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: funasr\nVersion: {version}\n"
            + ("Requires-Dist: missing-article-fixture-xyz\n" if case == "broken-dep" else "")
        )
    run = subprocess.run(["/bin/sh", "-c", script], env=child, cwd=tmp_path,
                         capture_output=True, timeout=30)
    assert (run.returncode == 0) == (case in {"ready", "newer"})
    assert record.exists() == (case in {"ready", "newer"})
    if record.exists():
        assert record.read_text().splitlines() == [
            "--host", "127.0.0.1", "--port", "8000", "--model", "sensevoice", "--device", "cpu"
        ]


@pytest.mark.parametrize("prefix", ["", "en/"])
def test_one_shot_client_is_the_reviewed_download(site_tree, prefix):
    soup = read_page(site_tree, prefix, SLUGS[0])
    href = "/static/examples/transcribe_one.py"
    assert soup.select_one(f'article a[download="transcribe_one.py"][href="{href}"]')
    assert hashlib.sha256((site_tree / href[1:]).read_bytes()).hexdigest() == (
        "12f4549bb10bd9a11ba3fa68b59f064daf368988131fa9d299f83b1f3d07ec15"
    )


@pytest.mark.parametrize("prefix,slug", PAGES)
def test_example_links_do_not_own_packaged_installation_or_schema(site_tree, prefix, slug):
    soup = read_page(site_tree, prefix, slug)
    for basename in ("http-server", "service-api"):
        route = f"/{prefix}docs/{basename}.html"
        links = [link for link in soup.select("article a[href]")
                 if urlsplit(link["href"]).path == route
                 and not urlsplit(link["href"]).netloc]
        assert links, route
        for link in links:
            assert re.search(r"example|示例", visible_text(link), re.I), (
                "Label the linked implementation rather than implying packaged ownership", route
            )
    authority = soup.select_one('article [data-http-contract="schema-authority"]')
    text = visible_text(authority)
    assert "/openapi.json" in text
    assert re.search(r"private|restricted|internal|私有|受限|内网|内部", text, re.I), text
    assert re.search(r"packaged|包内", text, re.I), text
    sources = [link for link in authority.select("a[href]") if re.fullmatch(
        r"https://github\.com/modelscope/FunASR/blob/[0-9a-f]{40}/funasr/bin/_server_app\.py",
        link["href"].split("#", 1)[0],
    )]
    assert sources, "Keep an immutable packaged-handler source next to the live-schema authority"
    for link in sources:
        visible_text(link)


@pytest.mark.parametrize("prefix,slug", PAGES)
def test_visible_version_boundary_separates_pinned_recipe_from_current_main(site_tree, prefix, slug):
    soup = read_page(site_tree, prefix, slug)
    notice = soup.select_one('article [data-http-contract="version-boundary"]')
    text = visible_text(notice)
    for value in ("1.4.15", "response_format=text", "application/json", "text/plain", "main"):
        assert value in text, (value, text)
    assert notice.find("a", href=f"/{prefix}docs/http-server.html#http-subtitles")
    assert "application/x-subrip" in text and "text/vtt" in text
    assert notice.select_one('a[href="https://github.com/modelscope/FunASR/pull/3874"]')
    source = "https://github.com/modelscope/FunASR/blob/be264e9382b4fef735536f3d278ee14514098a1a/funasr/bin/_server_app.py"
    assert notice.select_one(f'a[href="{source}"]')
    assert notice.find_next("table") == soup.select_one('[data-http-contract="formats"]')


def test_current_packaged_text_format_returns_plain_text():
    tree = ast.parse((REPO / "funasr/bin/_server_app.py").read_text())
    handler = next(node for node in ast.walk(tree)
                   if isinstance(node, ast.AsyncFunctionDef) and node.name == "transcribe")
    comparisons = [node for node in ast.walk(handler) if isinstance(node, ast.Compare)
                   and isinstance(node.left, ast.Name) and node.left.id == "response_format"]
    formats = set()
    for comparison in comparisons:
        value = ast.literal_eval(comparison.comparators[0])
        if isinstance(comparison.ops[0], ast.In):
            assert isinstance(value, tuple)
            formats.update(value)
        else:
            assert isinstance(comparison.ops[0], ast.Eq)
            formats.add(value)
    assert formats == {"verbose_json", "text", "srt", "vtt"}
    text_branch = next(node for node in ast.walk(handler) if isinstance(node, ast.If)
                       and node.test in comparisons
                       and ast.literal_eval(node.test.comparators[0]) == "text")
    returned = text_branch.body[0].value
    assert isinstance(returned, ast.Call) and returned.func.id == "PlainTextResponse"
    assert ast.dump(returned.args[0]) == ast.dump(ast.parse('result["text"]', mode="eval").body)


@pytest.mark.parametrize("command", [
    "funasr-server --model sensevoice",
    "funasr-server --host 0.0.0.0",
    "funasr-server --host 127.0.0.1; funasr-server --model sensevoice",
    "funasr-server --host 127.0.0.1 --host=0.0.0.0",
])
def test_command_parser_does_not_hide_unsafe_later_startups(command):
    soup = BeautifulSoup(f"<article><pre>{command}</pre></article>", "html.parser")
    with pytest.raises(AssertionError):
        for _, args in startup_commands(soup):
            assert_loopback(args)
