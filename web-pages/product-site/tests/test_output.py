from __future__ import annotations

import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest
from bs4 import BeautifulSoup


SITE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SITE_ROOT))

from build import build  # noqa: E402
from registry import BENCHMARK_FIELDS, load_registry  # noqa: E402
from validate import validate_output  # noqa: E402


@pytest.fixture(scope='module')
def built_site(tmp_path_factory):
    """Share one build among tests that only read the generated files."""
    output = tmp_path_factory.mktemp('product-site')
    build(output)
    return output


@pytest.fixture
def mutable_site(built_site, tmp_path):
    """Give each validation failure its own copy to corrupt."""
    return shutil.copytree(built_site, tmp_path / 'site')


def read_soup(path: Path) -> BeautifulSoup:
    return BeautifulSoup(path.read_text(encoding='utf-8'), 'html.parser')


def route_path(root: Path, route: str) -> Path:
    if route.endswith('/'):
        return root / route.lstrip('/') / 'index.html'
    return root / route.lstrip('/')


@pytest.mark.parametrize(
    ('relative', 'markers'),
    (
        (
            'index.html',
            ('工业语音工具箱', '高精度转写', '多语种与情感', '智能视频剪辑'),
        ),
        (
            'en/index.html',
            ('Production speech toolkit', 'High-accuracy ASR', 'Languages and emotion', 'AI video editing'),
        ),
    ),
)
def test_homepage_routes_each_project_by_workload(built_site, relative, markers):
    soup = read_soup(built_site / relative)
    section = soup.select_one('#projects')

    assert section
    rows = section.select('[data-project]')
    assert [row['data-project'] for row in rows] == [
        'funasr',
        'fun-asr',
        'sensevoice',
        'qwen-audio-jev',
        'funclip',
    ]
    assert {link['href'] for link in section.select('a[href]')} == {
        '/go/github',
        '/go/fun-asr',
        '/go/sensevoice',
        'https://github.com/QwenAudio/Qwen-Audio-Jev',
        '/go/funclip',
    }
    text = section.get_text(' ', strip=True)
    for marker in markers:
        assert marker in text


@pytest.mark.parametrize(
    ('relative', 'heading', 'routes'),
    (
        (
            'index.html',
            '为你的应用，选对模型。',
            ('/go/fun-asr', '/go/sensevoice', '/go/funclip', '/docs/moss-transcribe-diarize.html',
             '/docs/qwen-audio-jev.html', '/deploy/qwen-audio-jev.html', '/docs/qwen-audio-jev-finetuning.html',
             '/docs/turn-detection.html',
             'https://github.com/QwenAudio/Qwen-Audio-Jev/blob/9e2d72772d6bd57ae703ff9b9c13c3a21a6fdecb/docs/transcript-review.md#中文指南'),
        ),
        (
            'en/index.html',
            'The right model for your application.',
            ('/go/fun-asr', '/go/sensevoice', '/go/funclip', '/en/docs/moss-transcribe-diarize.html',
             '/en/docs/qwen-audio-jev.html', '/en/deploy/qwen-audio-jev.html', '/en/docs/qwen-audio-jev-finetuning.html',
             '/en/docs/turn-detection.html',
             'https://github.com/QwenAudio/Qwen-Audio-Jev/blob/9e2d72772d6bd57ae703ff9b9c13c3a21a6fdecb/docs/transcript-review.md'),
        ),
    ),
)
def test_homepage_surfaces_focused_repository_router_before_deployment_choice(
    built_site, relative, heading, routes
):
    soup = read_soup(built_site / relative)
    router = soup.select_one('[data-section="repository-router"]')
    selector = soup.select_one('[data-section="deployment-selector"]')

    assert router
    assert selector
    assert router.get_text(' ', strip=True).find(heading) >= 0
    assert list(soup.select('section')).index(router) < list(soup.select('section')).index(selector)
    assert tuple(link['href'] for link in router.select('.repository-router-links a[href]')) == routes[:4]
    entry = router.select_one('[data-jev-guides]')
    assert entry.h3.a.get_text(strip=True) == 'Qwen-Audio-Jev'
    assert entry.h3.a['href'] == 'https://github.com/QwenAudio/Qwen-Audio-Jev'
    assert [a['href'] for a in entry.select('.jev-guide-links a')] == list(routes[4:])
    assert read_soup(route_path(built_site, routes[5])).select_one('#commands')
    for path in (routes[4], routes[6], routes[7]):
        guide = read_soup(route_path(built_site, path))
        assert 'jev' in guide.select_one('.docs-article').get_text().lower()
    assert 'GitHub' in entry.select('a')[-1].get_text()


def test_every_deployment_page_has_operational_contract(built_site):
    registry = load_registry(SITE_ROOT / 'data' / 'deployments.json')

    for entry in registry['deployments']:
        for language in ('zh', 'en'):
            page = route_path(built_site, entry['routes'][language])
            soup = read_soup(page)
            assert soup.select_one('[data-field="verified-date"]')
            assert soup.select_one('[data-section="fit"]')
            assert soup.select_one('[data-section="commands"]')
            assert soup.select_one('[data-section="smoke-test"]')
            assert soup.select_one('[data-section="security"]')
            assert soup.select_one('[data-section="limitations"]')
            assert soup.select_one('[data-section="operations"]')
            assert soup.select_one('[data-section="evidence"]')


def test_deployment_pages_publish_accurate_discovery_metadata(built_site):
    registry = load_registry(SITE_ROOT / 'data' / 'deployments.json')

    for entry in registry['deployments']:
        for language in ('zh', 'en'):
            page = route_path(built_site, entry['routes'][language])
            soup = read_soup(page)
            metadata = json.loads(soup.select_one('script[type="application/ld+json"]').string)

            assert metadata['license'] == (
                'https://github.com/modelscope/FunASR/blob/main/LICENSE'
            )
            assert metadata['dateModified'] == entry['tested']['verified']


def test_deployment_sitemap_entries_use_registry_verification_dates(built_site):
    registry = load_registry(SITE_ROOT / 'data' / 'deployments.json')
    root = ET.parse(built_site / 'sitemap.xml').getroot()
    namespace = {'sitemap': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
    entries = {
        item.findtext('sitemap:loc', namespaces=namespace): item.findtext(
            'sitemap:lastmod', namespaces=namespace
        )
        for item in root.findall('sitemap:url', namespace)
    }

    for entry in registry['deployments']:
        for language in ('zh', 'en'):
            url = f"https://www.funasr.com{entry['routes'][language]}"
            assert entries[url] == entry['tested']['verified']


def test_detail_commands_come_from_registry(built_site):
    registry = load_registry(SITE_ROOT / 'data' / 'deployments.json')

    for entry in registry['deployments']:
        soup = read_soup(route_path(built_site, entry['routes']['en']))
        rendered = soup.get_text('\n')
        for command in entry['commands']['smoke']:
            assert command in rendered


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_audio_cpp_short_clip_uses_portable_binary_without_vad(built_site, prefix):
    page = read_soup(built_site / prefix / 'deploy/audio-cpp.html')
    assert page.select_one('a[href="#portable"]')
    example = page.select_one('#portable')
    assert example.select_one('button[data-copy-target="#portable-sensevoice"]')
    sample = example.select_one('audio')['src']
    assert (built_site / sample.lstrip('/')).read_bytes() == (SITE_ROOT / 'assets/audio/speech-sample.wav').read_bytes()
    script = example.select_one('#portable-sensevoice').get_text()
    assert '/releases/download/v0.9.9/audio-v0.9.9-bin-ubuntu-x64-cpu-portable.tar.gz' in script
    assert '/FunAudioLLM/SenseVoiceSmall-GGUF-audiocpp/resolve/' in script
    assert script.count('sha256sum -c') == 2
    assert f'https://www.funasr.com{sample}' in script
    assert '--family sense_asr' in script and '--backend cpu' in script
    assert '--request-option audio_chunk_mode=none' in script
    assert '--text-out transcript.txt' in script
    assert '欢迎大家来体验达摩院推出的语音识别模型。' in example.get_text()
    assert 'audiocpp_server' in page.select_one('#commands').get_text()


def test_moss_detail_renders_all_service_runtime_paths(built_site):
    for relative in (
        'deploy/moss-transcribe-diarize.html',
        'en/deploy/moss-transcribe-diarize.html',
    ):
        soup = read_soup(built_site / relative)
        paths = soup.select('[data-runtime-path]')

        assert [path['data-runtime-path'] for path in paths] == [
            'funasr-server',
            'vllm',
            'sglang-omni',
        ]
        rendered = '\n'.join(path.get_text('\n') for path in paths)
        assert 'funasr-server --model moss-transcribe-diarize' in rendered
        assert 'docker-compose.moss.yml' in rendered
        assert 'vllm serve OpenMOSS-Team/MOSS-Transcribe-Diarize' in rendered
        assert 'sgl-omni serve' in rendered
        assert 'response_format=diarized_json' in rendered
        assert 'response_format=verbose_json' in rendered


def test_private_api_works_from_an_empty_directory(built_site):
    """The wheel includes funasr-server but not examples/openai_api."""
    entries = load_registry(SITE_ROOT / 'data' / 'deployments.json')['deployments']
    entry = next(item for item in entries if item['id'] == 'openai-api')
    commands = entry['commands']
    install = '\n'.join(commands['install'])
    assert 'python -m pip install torch torchaudio' in install
    assert 'python -m pip install funasr fastapi uvicorn python-multipart' in install
    assert 'funasr==' not in install
    server = shlex.split(commands['launch'][0])
    assert server[0] == 'funasr-server'
    assert server[server.index('--host') + 1] == '127.0.0.1'
    assert server[server.index('--device') + 1] == 'cpu'
    assert server[server.index('--model') + 1] == 'sensevoice'
    base = 'http://127.0.0.1:' + server[server.index('--port') + 1]
    assert [shlex.split(c)[-1] for c in commands['health']] == [base + '/health', base + '/v1/models']
    fetch, upload = commands['smoke'][0].split(' | ')
    sample, = (built_site / 'assets/audio').glob('speech-sample.*.wav')
    assert shlex.split(fetch)[-1] == 'https://www.funasr.com/' + sample.relative_to(built_site).as_posix()
    request = shlex.split(upload)
    assert base + '/v1/audio/transcriptions' in request
    fields = {request[i + 1] for i, arg in enumerate(request) if arg == '-F'}
    assert {'file=@-;filename=sample.wav;type=audio/wav', 'model=sensevoice', 'response_format=verbose_json'} <= fields

    for lang, route in entry['routes'].items():
        soup = read_soup(route_path(built_site, route))
        for group, blocks in commands.items():
            for i, command in enumerate(blocks, 1):
                assert 'examples/openai_api' not in command
                target = f'#openai-api-{group}-{i}'
                assert soup.select_one(target).get_text() == command
                assert soup.select_one(f'button[data-copy-target="{target}"]')
        assert soup.select_one('audio')['src'] == '/' + sample.relative_to(built_site).as_posix()
        assert 'models_loaded' in soup.get_text()
        prefix = '/en' if lang == 'en' else ''
        for link in ('/docs/http-server.html#api-contract', '/deploy/realtime.html'):
            assert soup.select_one(f'a[href="{prefix}{link}"]')


@pytest.mark.parametrize('language, prefix', [('zh', ''), ('en', 'en/')])
def test_realtime_microphone_uses_the_local_html5_client(built_site, language, prefix):
    page = f'{prefix}deploy/realtime.html'
    guide = read_soup(built_site / page)
    clone = guide.select_one('#realtime-install-2').get_text()
    assert 'runtime/html5/static' in shlex.split(clone)
    assert guide.select_one('#commands a[href="#microphone"]')
    mic = guide.select_one('section#microphone')
    command = mic.select_one('#serve-microphone').get_text()
    assert shlex.split(command) == [
        'python', '-m', 'http.server', '8000', '--bind', '127.0.0.1',
        '--directory', 'FunASR/runtime/html5/static',
    ]
    assert mic.select_one('button[data-copy-target="#serve-microphone"]')
    for marker in ('http://127.0.0.1:8000/', 'ws://127.0.0.1:10095/', '2pass', '连接', '开始', '停止'):
        assert marker in mic.get_text()
    assert mic.select_one('a[href="#commands"]')
    rows = json.loads((built_site / f'search-{language}.json').read_text())
    for term in ('麦克风', 'live microphone'):
        assert [(r['url'], r['sections'][term]) for r in rows if term in r.get('start_for', [])] == [
            ('/' + page, 'microphone')
        ]


def test_realtime_page_checks_both_ends_of_the_local_connection(built_site):
    registry = load_registry(SITE_ROOT / 'data' / 'deployments.json')
    entry = next(item for item in registry['deployments'] if item['id'] == 'realtime')
    commands = entry['commands']
    install = '\n'.join(commands['install'])
    assert 'pip install funasr ' in install
    assert 'funasr==' not in install and ' -U ' not in install
    assert 'runtime/python/websocket' in install and 'runtime/funasr_api' in install

    server = shlex.split(commands['launch'][0])
    client = shlex.split(commands['smoke'][0])
    assert server[:2] == ['python', 'FunASR/runtime/python/websocket/funasr_wss_server.py']
    assert client[:2] == ['python', 'FunASR/runtime/python/websocket/funasr_wss_client.py']
    for argv in (server, client):
        assert argv[argv.index('--host') + 1] == '127.0.0.1'
        assert argv[argv.index('--port') + 1] == '10095'
    assert server[server.index('--certfile') + 1] == ''
    assert server[server.index('--device') + 1] == 'cpu'
    assert server[server.index('--ngpu') + 1] == '0'
    assert client[client.index('--ssl') + 1] == '0'
    assert client[client.index('--mode') + 1] == '2pass'
    assert client[client.index('--audio_in') + 1] == 'FunASR/runtime/funasr_api/asr_example.wav'
    assert 'ws://127.0.0.1:10095' in commands['health'][0]
    assert 'binary' in commands['health'][0]

    for relative in ('deploy/realtime.html', 'en/deploy/realtime.html'):
        soup = read_soup(built_site / relative)
        assert soup.select_one('.detail-actions a[href="/go/github"]')
        prefix, anchor = ('en/', 'real-time-speech-recognition') if relative.startswith('en/') else ('', '实时语音识别')
        protocol = f'{prefix}docs/websocket-protocol.html'
        assert soup.select_one(f'#commands a[href="/{prefix}docs/community.html#whisperlivekit"]')
        gateway = soup.select_one('h3#new-api')
        assert gateway and 'New API' in gateway.get_text()
        assert 'new_api_realtime.py' in gateway.find_next_sibling('p').get_text()
        for marker in ('funasr-2pass', '/v1/realtime', 'funasr.transcription.done', 'v1.0.0-rc.53'):
            assert marker in gateway.parent.get_text()
        assert gateway.parent.select_one('a[href$="/runtime/python/websocket#relay-captions-through-new-api"]')
        assert soup.select_one(f'a[href="/{protocol}#{anchor}"]')
        guide = read_soup(built_site / protocol)
        command = guide.find(id=anchor).find_next('pre').get_text()
        assert '--mode cpp-2pass' in command
        assert '--port 10096 --ssl 0' in command
        assert '--audio_in runtime/funasr_api/asr_example.wav' in command
        for group in ('install', 'launch', 'health', 'smoke'):
            for index, command in enumerate(commands[group], 1):
                target = f'#realtime-{group}-{index}'
                assert soup.select_one(target).get_text() == command
                assert soup.select_one(f'button[data-copy-target="{target}"]')
        text = soup.get_text(' ', strip=True)
        for marker in ('WS server started', '2pass-offline', 'events.jsonl', 'TLS'):
            assert marker in text


@pytest.mark.parametrize(
    ('relative', 'boundary'),
    (
        ('deploy/llama-cpp.html', 'Windows AMD'),
        ('en/deploy/llama-cpp.html', 'Windows AMD'),
    ),
)
def test_llama_cpp_pages_render_v026_download_matrix(built_site, relative, boundary):
    soup = read_soup(built_site / relative)
    section = soup.select_one('[data-section="downloads"]')

    assert section
    rows = section.select('[data-download-asset]')
    assert len(rows) == 10
    assert all(row.select_one('a[href*="runtime-llamacpp-v0.2.6"]') for row in rows)
    assert any('cuda-blackwell' in row.get_text(' ', strip=True).lower() for row in rows)
    assert all(len(row.select_one('[data-field="sha256"]').get_text(strip=True)) == 64 for row in rows)
    assert boundary in soup.get_text(' ', strip=True)
    text = soup.get_text(' ', strip=True)
    assert 'F16' in text
    assert 'initializing' in text
    assert 'resolving buffer type' in text
    assert 'backend ready' in text
    assert 'model ready' in text
    assert 'graph allocated' in text
    assert 'compute starting' in text


@pytest.mark.parametrize('relative', ('benchmarks.html', 'en/benchmarks.html'))
def test_benchmark_page_surfaces_v024_f16_stability(built_site, relative):
    soup = read_soup(built_site / relative)
    record = next(
        row
        for row in soup.select('[data-benchmark-record]')
        if 'SenseVoiceSmall F16 GGUF' in row.get_text(' ', strip=True)
    )
    text = record.get_text(' ', strip=True)

    assert 'runtime-llamacpp-v0.2.4' in text
    assert '100/100' in text
    assert '0 empty transcripts' in text
    assert 'not an accuracy study or production capacity promise' in text
    assert record.select_one(
        'a[href="https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.4"]'
    )


@pytest.mark.parametrize(
    ('relative', 'language_marker'),
    (
        ('deploy/sensevoice-native-server.html', '连接上限'),
        ('en/deploy/sensevoice-native-server.html', 'connection limit'),
    ),
)
def test_sensevoice_native_server_pages_render_operational_contract(
    built_site, relative, language_marker
):
    soup = read_soup(built_site / relative)
    text = soup.get_text(' ', strip=True)

    for marker in (
        'sensevoice-server',
        '/v1/audio/transcriptions',
        '/v1/realtime?intent=transcription',
        '--max-connections',
        '--max-audio-seconds',
        language_marker,
    ):
        assert marker in text


def test_benchmark_rows_have_complete_conditions(built_site):
    registry = load_registry(SITE_ROOT / 'data' / 'deployments.json')
    records = [record for entry in registry['deployments'] for record in entry['benchmarks']]
    soup = read_soup(built_site / 'en/benchmarks.html')
    rows = soup.select('[data-benchmark-record]')

    assert len(records) >= 3
    assert len(rows) == len(records)
    for record in records:
        assert all(record.get(field) for field in BENCHMARK_FIELDS)
    for row in rows:
        assert row.select_one('[data-field="benchmark-hardware"]')
        assert row.select_one('[data-field="benchmark-settings"]')
        assert row.select_one('[data-field="benchmark-timing"]')
        assert row.select_one('[data-field="benchmark-source"]')
        assert row.select_one('[data-field="benchmark-qualification"]')


def test_benchmark_page_warns_against_cross_profile_claims(built_site):
    for relative in ('benchmarks.html', 'en/benchmarks.html'):
        soup = read_soup(built_site / relative)
        warning = soup.select_one('[data-benchmark-warning]')
        assert warning
        assert 'RTFx' in warning.get_text()


@pytest.mark.parametrize(
    ('relative', 'release_caveat'),
    (
        ('benchmarks.html', '不代表 SGLang-Omni 已发布该集成'),
        ('en/benchmarks.html', 'not a released SGLang-Omni integration'),
    ),
)
def test_rtx4090_community_benchmark_is_bilingual_and_qualified(
    built_site, relative, release_caveat
):
    soup = read_soup(built_site / relative)
    section = soup.select_one('[data-community-benchmark="rtx4090"]')

    assert section
    text = section.get_text(' ', strip=True)
    for marker in ('105,067', '16.11 GiB', '0.0175', '0.0164', release_caveat):
        assert marker in text

    links = {link.get('href') for link in section.select('a[href]')}
    assert {
        'https://github.com/sgl-project/sglang-omni/issues/1170',
        'https://github.com/sgl-project/sglang-omni/issues/1120',
        'https://github.com/sgl-project/sglang-omni/pull/1171',
        'https://gist.github.com/wirybeaver/ffa8a07f89066654a271a45b21592d25',
    } <= links


def test_manifest_contains_all_detail_and_benchmark_routes(built_site):
    manifest = __import__('json').loads(
        (built_site / 'deployment-manifest.json').read_text(encoding='utf-8')
    )
    routes = {page['route'] for page in manifest['pages']}
    registry = load_registry(SITE_ROOT / 'data' / 'deployments.json')
    expected = {
        entry['routes'][language]
        for entry in registry['deployments']
        for language in ('zh', 'en')
    }
    expected.update({'/benchmarks.html', '/en/benchmarks.html'})

    assert expected <= routes


@pytest.mark.parametrize('prefix', ('', 'en/'))
def test_sensevoice_cpu_example_uses_the_files_it_downloads(built_site, prefix):
    page = read_soup(built_site / prefix / 'llama-cpp.html')
    assert page.select_one('a[href$="/releases/tag/runtime-llamacpp-v0.2.6"]')
    assert page.select_one('a[href$="/sensevoice-server#try-live-captions-on-cpu"]')
    commands = page.select_one('#sensevoice-example').get_text().strip().splitlines()
    files = [line.split(' -o ')[1] for line in commands[:-1]]
    assert files == ['sensevoice-small-q8.gguf', 'fsmn-vad.gguf', 'sample.wav']
    for line, name in zip(commands, files):
        assert f'/{name} -o {name}' in line
    assert commands[-1] == (
        './llama-funasr-sensevoice -m sensevoice-small-q8.gguf --vad fsmn-vad.gguf -a sample.wav'
    )
    deploy = read_soup(built_site / prefix / 'deploy/llama-cpp.html')
    assert ' -o funasr-llamacpp/sample.wav' in deploy.get_text()
    for step in ('launch', 'smoke', 'health'):
        command = deploy.select_one(f'#llama-cpp-{step}-1').get_text()
        assert command.startswith('(cd funasr-llamacpp && ') and command.endswith(')')
        assert 'sample.wav' in command
    assert 'grep -F' in deploy.select_one('#llama-cpp-smoke-1').get_text()


@pytest.mark.parametrize('prefix', ('', 'en/'))
def test_cpu_platform_choices_before_download(built_site, prefix):
    path = f'/{prefix}deploy/llama-cpp.html'
    browser = 'https://www.funasr.com/tools/sensevoice/' + ('' if prefix else '?lang=zh')
    guide = read_soup(built_site / prefix / 'deploy/llama-cpp.html')
    examples = read_soup(built_site / prefix / 'llama-cpp.html')
    for page, target in ((examples, path), (guide, '')):
        for anchor in ('cpu-starter', 'windows-subtitles', 'runtime-downloads'):
            assert page.select_one(f'a[href="{target}#{anchor}"]')
            assert guide.select_one(f'#{anchor}')
        trial = page.select_one(f'a[href="{browser}"]')
        assert 'ONNX' in trial.parent.get_text() and '256 MB' in trial.parent.get_text()
        for term in ('Windows 10/11 x64', '246 MiB', 'glibc 2.38', 'macOS 26', '264 MB'):
            assert term in page.get_text()
    download = guide.select_one('#cpu-starter a[download]')
    before = ' '.join(download.find_all_previous(string=True))
    for term in ('macOS 26', 'glibc 2.38', '264 MB', 'ONNX'):
        assert term in before
    assert guide.select_one('#runtime-downloads [data-download-asset]')
    assert guide.select_one('#cpu-starter a[href="#cpu-source"]')
    assert guide.select_one('#cpu-source')
    build = guide.select_one('#cpu-build').get_text()
    assert 'cmake --build build --target llama-funasr-sensevoice' in build
    assert build.splitlines()[-1] == (
        'bash transcribe.sh --binary ./build/bin/llama-funasr-sensevoice'
        + ('' if prefix else ' --hub modelscope')
    )
    assert build in (SITE_ROOT.parents[1] / 'runtime/llama.cpp/cpu-starter.md').read_text()
    for key in ('sensevoice', 'paraformer', 'nano'):
        assert examples.select_one(f'#{key}-cpu + p a[href="{path}#runtime-downloads"]')


@pytest.mark.parametrize('prefix', ('', 'en/'))
def test_desktop_dictation_and_classroom_setup(built_site, prefix):
    community = f'/{prefix}docs/community.html'
    guide = read_soup(built_site / community.lstrip('/'))
    for slug in ('handy', 'voiceink', 'openmaic'):
        assert guide.find('h2', id=slug)
        sources = ['ecosystem.html']
        if slug != 'openmaic':
            sources.extend(['deploy/llama-cpp.html', 'llama-cpp.html'])
        for path in sources:
            page = read_soup(built_site / prefix / path)
            assert page.select_one(f'a[href="{community}#{slug}"]')

    link = guide.select_one('a[download="openmaic.yml"]')
    config = SITE_ROOT.parents[1] / 'examples/openai_api/openmaic.yml'
    assert link.find_previous('h2')['id'] == 'openmaic'
    assert link['href'].startswith('/assets/workflows/openmaic.')
    assert (built_site / link['href'].lstrip('/')).read_bytes() == config.read_bytes()
    assert config.read_text(encoding='utf-8').strip() in guide.get_text()
    steps = link.find_next('ol')
    assert steps.find_previous('h2')['id'] == 'openmaic'
    labels = (
        ('Individual setup', 'Manage providers', 'Try it out')
        if prefix
        else ('分项配置', '管理服务商', '试一试识别')
    )
    for step, label in zip(steps.find_all('li', recursive=False), labels, strict=True):
        assert label in step.get_text()

    assert guide.select_one('a[href="https://github.com/Beingpax/VoiceInk/releases/tag/v2.31"]')


@pytest.mark.parametrize('prefix', ('', 'en/'))
def test_cpu_starter_download(built_site, prefix):
    page = read_soup(built_site / prefix / 'deploy/llama-cpp.html')
    quickstart = read_soup(built_site / prefix / 'llama-cpp.html')
    assert quickstart.select_one(f'a[href="/{prefix}deploy/llama-cpp.html#cpu-starter"]')
    section = page.select_one('#cpu-starter')
    assert page.select_one('a[href="#cpu-starter"]')
    assert '我想问我在滨海新区有房。' in section.get_text()
    assert section.select_one('#cpu-sample').get_text() == (
        'bash transcribe.sh' if prefix else 'bash transcribe.sh --hub modelscope'
    )
    assert section.select_one('#cpu-srt').get_text() == 'bash transcribe.sh --offline --srt sample.srt'
    assert section.select_one('#cpu-serve').get_text() == 'bash transcribe.sh --offline --serve'
    assert 'http://127.0.0.1:8000/v1' in section.get_text()
    audio = built_site / section.select_one('audio')['src'].lstrip('/')
    download = built_site / section.select_one('a[download]')['href'].lstrip('/')
    assert hashlib.sha256(download.read_bytes()).hexdigest() in section.get_text()
    runtime = SITE_ROOT.parents[1] / 'runtime/llama.cpp'
    with zipfile.ZipFile(download) as archive:
        assert len(archive.namelist()) == 5
        for name, source in (
            ('sample.wav', audio), ('transcribe.sh', runtime / 'transcribe.sh'),
            ('server/funasr_gguf_server.py', runtime / 'server/funasr_gguf_server.py'),
            ('README.md', runtime / 'cpu-starter.md'), ('LICENSE', SITE_ROOT.parents[1] / 'LICENSE'),
        ):
            assert archive.read('funasr-cpu/' + name) == source.read_bytes()
    assert audio.read_bytes() == (runtime / 'tests/sample.wav').read_bytes()


@pytest.mark.skipif(not shutil.which('bash'), reason='Requires Bash')
def test_cpu_starter_preserves_existing_subtitles(built_site, tmp_path):
    with zipfile.ZipFile(built_site / 'assets/downloads/funasr-cpu.zip') as archive:
        archive.extractall(tmp_path)
    folder = tmp_path / 'funasr-cpu'
    output = folder / 'my captions.srt'
    output.write_text('original')
    result = subprocess.run(
        ['bash', 'transcribe.sh', '--offline', '--srt', output.name],
        cwd=folder, text=True, capture_output=True, timeout=10,
    )
    assert result.returncode and 'Refusing to overwrite' in result.stderr
    assert output.read_text() == 'original'
    assert not (folder / 'funasr-cache').exists()


@pytest.mark.skipif(not shutil.which('bash'), reason='Requires Bash')
def test_cpu_starter_server_options(built_site, tmp_path):
    with zipfile.ZipFile(built_site / 'assets/downloads/funasr-cpu.zip') as archive:
        archive.extractall(tmp_path)
    folder = tmp_path / 'funasr-cpu'
    for args, message in (
        (['--port', '8888'], 'requires --serve'),
        (['--serve', '--port', '65536'], 'Specify a port'),
        (['--serve', 'sample.wav'], 'without --srt or a recording'),
        (['--serve', '--srt', 'demo.srt'], 'without --srt or a recording'),
    ):
        result = subprocess.run(
            ['bash', 'transcribe.sh', '--offline', *args], cwd=folder,
            text=True, capture_output=True, timeout=10,
        )
        assert result.returncode and message in result.stderr
    assert not (folder / 'funasr-cache').exists()
    assert not (folder / 'demo.srt').exists()


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_compare_asr_sample_and_download(built_site, tmp_path, prefix):
    page = read_soup(built_site / prefix / 'models.html')
    section = page.select_one('#compare-asr')
    player = section.select_one('audio[controls]')
    assert player['preload'] == 'none'
    sample = built_site / player['src'].lstrip('/')
    # These three transcripts and phrase boundaries are specific to this recording.
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == (
        'a1bd32dc78493c123f9625a66deee562aed2895f53fbc39f2cca3be7e6f4f20f'
    )
    assert [a['href'] for a in section.select('dt a')] == [
        '/go/fun-asr', '/go/sensevoice', '/go/github',
    ]
    assert '<|zh|><|NEUTRAL|><|Speech|><|woitn|>' in section.get_text()
    tokens = section.select('button[data-start]')
    assert ''.join(item.b.get_text() for item in tokens) == '欢迎大家来体验达摩院推出的语音识别模型'
    assert [(int(item['data-start']), int(item['data-stop'])) for item in tokens] == [
        (870, 1350), (1370, 1770), (1770, 2410), (2490, 3030),
        (3030, 3710), (3710, 4610), (4610, 5245),
    ]
    package = section.select_one('a[download]')['href']
    assert package == '/assets/downloads/compare-asr.zip'
    with zipfile.ZipFile(built_site / package.lstrip('/')) as archive:
        assert archive.namelist() == [
            'compare-asr/compare_asr.py', 'compare-asr/sample.wav',
            'compare-asr/AUDIO.md', 'compare-asr/LICENSE',
        ]
        assert archive.read('compare-asr/sample.wav') == sample.read_bytes()
        assert archive.read('compare-asr/compare_asr.py') == (
            SITE_ROOT.parents[1] / 'examples/compare_asr.py'
        ).read_bytes()
        archive.extractall(tmp_path)
    script = tmp_path / 'compare-asr/compare_asr.py'
    for args in (['--model', 'unknown'], ['not-found.wav']):
        result = subprocess.run([sys.executable, '-I', '-S', script, *args],
                                cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode == 2 and 'error:' in result.stderr


def test_old_llama_routes_point_to_product_pages(built_site):
    for relative, expected in (
        ('llama-cpp.html', '/deploy/llama-cpp.html'),
        ('en/llama-cpp.html', '/en/deploy/llama-cpp.html'),
    ):
        soup = read_soup(built_site / relative)
        assert soup.select_one('link[rel="canonical"]')['href'].endswith(expected)
        assert soup.select_one('[data-primary-nav] a[href$="/deploy/"]') or soup.select_one(
            '[data-primary-nav] a[href$="/en/deploy/"]'
        )


@pytest.mark.parametrize('relative', ('models.html', 'en/models.html'))
def test_model_pages_use_attributed_repository_routes(built_site, relative):
    soup = read_soup(built_site / relative)
    hrefs = {link.get('href') for link in soup.select('a[href]')}

    assert '/go/fun-asr' in hrefs
    assert '/go/sensevoice' in hrefs
    assert 'https://github.com/QwenAudio/Fun-ASR' not in hrefs
    assert 'https://github.com/QwenAudio/SenseVoice' not in hrefs


@pytest.mark.parametrize(
    ('relative', 'third_party_marker'),
    (
        ('models.html', '第三方模型'),
        ('en/models.html', 'third-party model'),
    ),
)
def test_model_pages_surface_moss_with_accurate_ownership_and_deployment(
    built_site, relative, third_party_marker
):
    soup = read_soup(built_site / relative)
    card = next(
        item
        for item in soup.select('.model-card')
        if 'MOSS-Transcribe-Diarize' in item.get_text(' ', strip=True)
    )
    text = card.get_text(' ', strip=True)
    hrefs = {link.get('href') for link in card.select('a[href]')}

    assert 'OpenMOSS-Team/MOSS-Transcribe-Diarize' in text
    assert third_party_marker in text
    assert 'VAD' in text
    assert 'https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize' in hrefs
    assert ('/deploy/moss-transcribe-diarize.html' if relative == 'models.html' else '/en/deploy/moss-transcribe-diarize.html') in hrefs


@pytest.mark.parametrize('relative', ('ecosystem.html', 'en/ecosystem.html'))
def test_ecosystem_pages_use_attributed_funclip_route(built_site, relative):
    soup = read_soup(built_site / relative)
    hrefs = {link.get('href') for link in soup.select('a[href]')}

    assert '/go/funclip' in hrefs
    assert 'https://github.com/modelscope/FunClip' not in hrefs


@pytest.mark.parametrize(('prefix', 'language'), (('', 'zh'), ('en/', 'en')))
def test_local_dictation_and_meeting_guides(built_site, prefix, language):
    ecosystem = read_soup(built_site / prefix / 'ecosystem.html')
    for project, target in (
        ('OpenWhispr', 'deploy/llama-cpp.html#cpu-server'),
        ('OpenClaw', 'docs/agent-integration.html#openclaw'),
    ):
        link = ecosystem.select_one(f'.card-desc a[href="/{prefix}{target}"]')
        assert link and project in link.find_parent(class_='card').select_one('.card-title').get_text()
        page, anchor = target.split('#')
        assert read_soup(built_site / prefix / page).find(id=anchor)

    desktop = read_soup(built_site / prefix / 'deploy/llama-cpp.html')
    assert desktop.select_one('#cpu-server + p a[href="#cpu-starter"]')
    entries = json.loads((built_site / f'search-{language}.json').read_text())
    for query, page, section in (
        ('openwhispr', 'deploy/llama-cpp.html', 'cpu-server'),
        ('openclaw', 'docs/agent-integration.html', 'openclaw'),
        ('new api', 'deploy/realtime.html', 'new-api'),
        ('new-api', 'deploy/realtime.html', 'new-api'),
    ):
        matches = [row for row in entries if query in row.get('start_for', [])]
        assert [row['url'] for row in matches] == [f'/{prefix}{page}']
        assert matches[0]['sections'][query] == section


@pytest.mark.parametrize('relative', ('ecosystem.html', 'en/ecosystem.html'))
def test_ecosystem_surfaces_orca_sensevoice_desktop_integration(built_site, relative):
    soup = read_soup(built_site / relative)
    anchor = soup.select_one(
        '.card-title a[href="https://github.com/stablyai/orca"]'
    )

    assert anchor
    card = anchor.find_parent(class_='card')
    assert card
    links = {link.get('href') for link in card.select('a[href]')}
    assert 'https://github.com/stablyai/orca/pull/7436' in links
    assert 'https://github.com/stablyai/orca/releases/tag/v1.4.159-rc.1' in links
    text = card.get_text(' ', strip=True)
    for marker in ('SenseVoice', 'macOS', 'Linux', 'Windows', 'v1.4.158'):
        assert marker in text


@pytest.mark.parametrize('relative', ('ecosystem.html', 'en/ecosystem.html'))
def test_ecosystem_surfaces_merged_whisperlivekit_sensevoice_backend(
    built_site, relative
):
    soup = read_soup(built_site / relative)
    anchor = soup.select_one(
        '.card-title a[href="https://github.com/QuentinFuxa/WhisperLiveKit"]'
    )

    assert anchor
    card = anchor.find_parent(class_='card')
    assert card
    links = {link.get('href') for link in card.select('a[href]')}
    assert 'https://github.com/QuentinFuxa/WhisperLiveKit/pull/385' in links
    prefix = 'en/' if relative.startswith('en/') else ''
    assert f'/{prefix}docs/community.html#whisperlivekit' in links
    text = card.get_text(' ', strip=True)
    for marker in ('SenseVoiceSmall', 'LocalAgreement', 'VAC/VAD', 'timestamp'):
        assert marker in text


@pytest.mark.parametrize('relative', ('ecosystem.html', 'en/ecosystem.html'))
def test_ecosystem_surfaces_released_subtitle_edit_funasr_backends(
    built_site, relative
):
    soup = read_soup(built_site / relative)
    anchor = soup.select_one(
        '.card-title a[href="https://github.com/SubtitleEdit/subtitleedit"]'
    )

    assert anchor
    card = anchor.find_parent(class_='card')
    assert card
    links = {link.get('href') for link in card.select('a[href]')}
    assert {
        'https://github.com/SubtitleEdit/subtitleedit/pull/13063',
        'https://github.com/SubtitleEdit/subtitleedit/releases/tag/v5.2.0-beta2',
    } <= links
    text = card.get_text(' ', strip=True)
    for marker in (
        'CrispASR',
        'Fun-ASR Nano',
        'SenseVoice',
        'Q4',
        'Q8',
        'F16',
        'Windows',
        'macOS',
        'Linux',
        'v5.2.0-beta2',
    ):
        assert marker in text


@pytest.mark.parametrize('relative', ('ecosystem.html', 'en/ecosystem.html'))
def test_ecosystem_refresh_tracks_current_release_and_merged_native_runtime(
    built_site, relative
):
    soup = read_soup(built_site / relative)
    text = soup.get_text(' ', strip=True)

    assert '37K+' not in text and '54.3K stars' not in text
    assert not soup.select('.card-stars')
    prefix = 'en/' if relative.startswith('en/') else ''
    routes = {a['href'] for a in soup.select('.task-links a[href]')}
    assert routes == {
        f'/{prefix}docs/workflows.html#langflow',
        f'/{prefix}docs/agent-integration.html#langchain',
        f'/{prefix}docs/agent-integration.html#livekit-agents',
        f'/{prefix}docs/qwen-audio-jev-finetuning.html#jev-ms-swift',
    }
    swift = soup.select_one('a[href="https://github.com/modelscope/ms-swift"]').find_parent(class_='card')
    recipes = {a['href'] for a in swift.select('.card-desc a[href]')}
    assert recipes == {
        f'/{prefix}docs/qwen-audio-jev-finetuning.html#jev-ms-swift',
        f'/{prefix}docs/native-transformers.html#nano-ms-swift',
        f'/{prefix}docs/training.html#sensevoice-ms-swift',
    }
    for link in routes | recipes:
        page, fragment = link[1:].split('#')
        assert read_soup(built_site / page).find(id=fragment)
    assert soup.select_one(f'a[href="/{prefix}docs/native-transformers.html"]')
    assert soup.select_one('a[href="https://docs.pipecat.ai/api-reference/server/services/stt/funasr"]')
    assert soup.select_one(
        'a[href="https://github.com/modelscope/FunClip/releases/latest"]'
    )

    anchor = soup.select_one(
        '.card-title a[href="https://github.com/0xShug0/audio.cpp"]'
    )
    assert anchor
    card = anchor.find_parent(class_='card')
    assert card
    links = {link.get('href') for link in card.select('a[href]')}
    assert {
        'https://github.com/0xShug0/audio.cpp/pull/155',
        'https://github.com/0xShug0/audio.cpp/blob/1778b23a5f6a4951c788e4bb0e7baa04f20012a2/docs/models/fun_asr_nano.md',
    } <= links
    card_text = card.get_text(' ', strip=True)
    for marker in ('Fun-ASR-Nano', 'CPU', 'CUDA', 'CLI', 'OpenAI'):
        assert marker in card_text


@pytest.mark.parametrize('prefix', ('', 'en/'))
def test_jev_model_card_routes_to_source_and_audio_cpp(built_site, prefix):
    model = read_soup(built_site / prefix / 'models.html').select_one('#qwen-audio-jev')
    guide = read_soup(built_site / prefix / 'ecosystem.html').select_one('#audio-cpp-jev')
    assert model and guide
    assert model.select_one(f'a[href="/{prefix}ecosystem.html#audio-cpp-jev"]')
    for section in (model, guide):
        assert section.select_one('a[href="https://github.com/QwenAudio/Qwen-Audio-Jev"]')
    assert guide.select_one(f'a[href="/{prefix}deploy/qwen-audio-jev.html"]')
    assert guide.select_one(
        'a[href="https://huggingface.co/audio-cpp/Audio-Decision/tree/main/qwen-audio-jev"]'
    )
    assert guide.select_one(
        'a[href="https://github.com/0xShug0/audio.cpp/blob/'
        'd6a633d1fdc0c5f88f9df385750b305dadf95528/docs/models/qwen_audio_jev.md"]'
    )
    assert 'Q8' in guide.get_text()
    assert '1.26 GB' in guide.get_text()


@pytest.mark.parametrize('relative', ('ecosystem.html', 'en/ecosystem.html'))
def test_gpt_sovits_card_exposes_the_merged_qwen3_runtime_contract(
    built_site, relative
):
    soup = read_soup(built_site / relative)
    anchor = soup.select_one(
        '.card-title a[href="https://github.com/RVC-Boss/GPT-SoVITS"]'
    )
    assert anchor
    card = anchor.find_parent(class_='card')
    assert card
    links = {link.get('href') for link in card.select('a[href]')}
    assert {
        'https://github.com/RVC-Boss/GPT-SoVITS/pull/2801',
        'https://github.com/RVC-Boss/GPT-SoVITS/pull/2803',
        'https://github.com/RVC-Boss/GPT-SoVITS/pull/2824',
    } <= links
    text = card.get_text(' ', strip=True)
    for marker in ('Fun-ASR-Nano', 'Transformers', '>=4.51,<5', 'Qwen3', 'KeyError'):
        assert marker in text


@pytest.mark.parametrize(
    ('relative', 'peer', 'markers'),
    (
        (
            'blog/subtitle-edit-fun-asr-sensevoice-local-subtitles.html',
            '/en/blog/subtitle-edit-fun-asr-sensevoice-local-subtitles.html',
            ('视频', '字幕', '当前是 beta 版本'),
        ),
        (
            'en/blog/subtitle-edit-fun-asr-sensevoice-local-subtitles.html',
            '/blog/subtitle-edit-fun-asr-sensevoice-local-subtitles.html',
            ('video', 'subtitles', 'currently a beta release'),
        ),
    ),
)
def test_subtitle_edit_blog_is_bilingual_and_evidence_backed(
    built_site, relative, peer, markers
):
    page = built_site / relative
    soup = read_soup(page)
    text = soup.get_text(' ', strip=True)

    assert soup.select_one('link[rel="canonical"]')['href'].endswith('/' + relative)
    assert soup.select_one(f'link[rel="alternate"][href$="{peer}"]')
    image = soup.select_one('article img[src]')
    assert image
    assert (built_site / image['src'].lstrip('/')).is_file()
    links = {link.get('href') for link in soup.select('a[href]')}
    assert {
        'https://github.com/SubtitleEdit/subtitleedit',
        'https://github.com/SubtitleEdit/subtitleedit/pull/13063',
        'https://github.com/SubtitleEdit/subtitleedit/releases/tag/v5.2.0-beta2',
        '/go/fun-asr',
        '/go/sensevoice',
    } <= links
    for marker in (
        'Video',
        'Audio to text',
        'Crisp ASR Fun-ASR Nano',
        'Crisp ASR SenseVoice',
        'Q4',
        'Q8',
        'F16',
        'Windows',
        'macOS',
        'Linux',
        'v5.2.0-beta2',
        *markers,
    ):
        assert marker in text


@pytest.mark.parametrize(
    ('relative', 'href'),
    (
        (
            'blog/index.html',
            '/blog/subtitle-edit-fun-asr-sensevoice-local-subtitles.html',
        ),
        (
            'en/blog/index.html',
            '/en/blog/subtitle-edit-fun-asr-sensevoice-local-subtitles.html',
        ),
    ),
)
def test_blog_indexes_surface_subtitle_edit_release(built_site, relative, href):
    soup = read_soup(built_site / relative)

    archive_route = '/' + str(Path(relative).parent) + '/archive/'
    assert soup.select_one(f'[data-blog-more] a[href="{archive_route}"]')
    assert not soup.select_one(f'[data-blog-story][href="{href}"]')
    archive = read_soup(built_site / archive_route.lstrip('/') / 'index.html')
    assert archive.select_one(f'a[href="{href}"]')
    assert read_soup(built_site / href.lstrip('/')).select_one('article h1')


def test_complete_build_passes_output_validation(built_site):
    assert validate_output(built_site) == []


def test_tab_icon_matches_the_square_fallback(built_site):
    soup = read_soup(built_site / 'index.html')
    icon, = soup.head.select('link[rel~="icon"]')
    assert icon['type'] == 'image/png'
    fallback = (built_site / 'favicon.ico').read_bytes()
    assert fallback.startswith(b'\x89PNG\r\n\x1a\n')
    assert fallback[16:20] == fallback[20:24]  # PNG width and height
    assert (built_site / icon['href'].lstrip('/')).read_bytes() == fallback


def test_inconsistent_tab_icons_fail_validation(mutable_site):
    for name in ('index.html', 'voice/index.html', 'en/models.html'):
        path = mutable_site / name
        soup = read_soup(path)
        icon, = soup.head.select('link[rel~="icon"]')
        if name == 'index.html':
            icon.decompose()
        elif name == 'voice/index.html':
            icon['href'] = '../logo.png'
        else:
            soup.head.append(soup.new_tag('link', rel='shortcut icon', href='/logo.png'))
        path.write_text(str(soup), encoding='utf-8')
    errors = validate_output(mutable_site)
    for name in ('index.html', 'voice/index.html', 'en/models.html'):
        assert any(error.startswith(f'/{name}: expected one site favicon') for error in errors)


def test_broken_internal_link_fails_validation(mutable_site):
    page = mutable_site / 'index.html'
    html = page.read_text(encoding='utf-8')
    page.write_text(html.replace('/deploy/', '/missing/', 1), encoding='utf-8')

    assert '/index.html: broken internal link /missing/' in validate_output(mutable_site)


def test_missing_language_peer_fails_validation(mutable_site):
    (mutable_site / 'en/deploy/vllm.html').unlink()

    assert any('missing hreflang peer' in error for error in validate_output(mutable_site))


def test_duplicate_id_and_invalid_json_ld_fail_validation(mutable_site):
    page = mutable_site / 'deploy/vllm.html'
    html = page.read_text(encoding='utf-8')
    html = html.replace('id="commands"', 'id="main"', 1)
    html = html.replace('"@context": "https://schema.org"', 'not-json', 1)
    page.write_text(html, encoding='utf-8')
    errors = validate_output(mutable_site)

    assert '/deploy/vllm.html: duplicate id main' in errors
    assert '/deploy/vllm.html: invalid JSON-LD' in errors


def test_hashed_asset_tampering_fails_validation(mutable_site):
    manifest = __import__('json').loads(
        (mutable_site / 'deployment-manifest.json').read_text(encoding='utf-8')
    )
    asset = next(iter(manifest['assets']))
    with (mutable_site / asset.lstrip('/')).open('ab') as stream:
        stream.write(b'changed')

    assert any(f'asset hash mismatch {asset}' in error for error in validate_output(mutable_site))


@pytest.mark.parametrize(
    ('relative', 'peer', 'markers'),
    (
        (
            'blog/funasr-v1-4-3-pypi-release.html',
            '/en/blog/funasr-v1-4-3-pypi-release.html',
            ('FunASR v1.4.3', 'Silero VAD', '固定 K', '167', 'SHA256SUMS-v1.4.3'),
        ),
        (
            'en/blog/funasr-v1-4-3-pypi-release.html',
            '/blog/funasr-v1-4-3-pypi-release.html',
            ('FunASR v1.4.3', 'Silero VAD', 'fixed-K', '167', 'SHA256SUMS-v1.4.3'),
        ),
    ),
)
def test_v1_4_3_release_blog_is_bilingual_and_verifiable(
    built_site, relative, peer, markers
):
    soup = read_soup(built_site / relative)
    text = soup.get_text(' ', strip=True)

    assert soup.select_one('link[rel="canonical"]')['href'].endswith('/' + relative)
    assert soup.select_one(f'link[rel="alternate"][href$="{peer}"]')
    assert soup.select_one('script[type="application/ld+json"]')
    assert soup.select_one('a[href="https://github.com/modelscope/FunASR/releases/tag/v1.4.3"]')
    for marker in markers:
        assert marker in text

    root = ET.parse(built_site / 'sitemap.xml').getroot()
    namespace = {'sitemap': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
    urls = {
        item.findtext('sitemap:loc', namespaces=namespace)
        for item in root.findall('sitemap:url', namespace)
    }
    assert f'https://www.funasr.com/{relative}' in urls


@pytest.mark.parametrize(
    ('relative', 'peer', 'markers'),
    (
        (
            'blog/funasr-v1-4-14-portable-source-release.html',
            '/en/blog/funasr-v1-4-14-portable-source-release.html',
            (
                'FunASR v1.4.14',
                '可移植源码包',
                'MOSS-Transcribe-Diarize',
                '13 个 v1.4.14 资产',
                '10 个镜像运行时',
                '含 Blackwell 运行时',
                'SHA256SUMS',
            ),
        ),
        (
            'en/blog/funasr-v1-4-14-portable-source-release.html',
            '/blog/funasr-v1-4-14-portable-source-release.html',
            (
                'FunASR v1.4.14',
                'Portable Source Archives',
                'MOSS-Transcribe-Diarize',
                '13 v1.4.14 assets',
                '10 mirrored runtimes',
                'including the Blackwell runtime',
                'SHA256SUMS',
            ),
        ),
    ),
)
def test_v1_4_14_release_blog_is_bilingual_and_verifiable(
    built_site, relative, peer, markers
):
    soup = read_soup(built_site / relative)
    text = soup.get_text(' ', strip=True)

    assert soup.select_one('link[rel="canonical"]')['href'].endswith('/' + relative)
    assert soup.select_one(f'link[rel="alternate"][href$="{peer}"]')
    assert soup.select_one('script[type="application/ld+json"]')
    assert soup.select_one('a[href="https://github.com/modelscope/FunASR/releases/tag/v1.4.14"]')
    assert soup.select_one('a[href="https://pypi.org/project/funasr/1.4.14/"]')
    assert soup.select_one(
        'a[href="https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6"]'
    )
    assert soup.select_one(
        'a[href="https://github.com/modelscope/FunASR/releases/download/'
        'v1.4.14/funasr-llamacpp-windows-x64-cuda-blackwell.zip"]'
    )
    for marker in markers:
        assert marker in text

    root = ET.parse(built_site / 'sitemap.xml').getroot()
    namespace = {'sitemap': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
    urls = {
        item.findtext('sitemap:loc', namespaces=namespace)
        for item in root.findall('sitemap:url', namespace)
    }
    assert f'https://www.funasr.com/{relative}' in urls


@pytest.mark.parametrize(
    ('relative', 'feature_href', 'history_href'),
    (
        (
            'blog/index.html',
            '/blog/funclip-v2-2-0-moss-speaker-clipping.html',
            '/blog/funasr-v1-4-14-portable-source-release.html',
        ),
        (
            'en/blog/index.html',
            '/en/blog/funclip-v2-2-0-moss-speaker-clipping.html',
            '/en/blog/funasr-v1-4-14-portable-source-release.html',
        ),
    ),
)
def test_blog_index_features_latest_release_and_preserves_history(
    built_site, relative, feature_href, history_href
):
    soup = read_soup(built_site / relative)
    feature = soup.select_one(f'[data-blog-lead] a[href="{feature_href}"]')

    assert feature
    assert feature.select_one('h2').get_text(' ', strip=True)
    assert 'FunClip v2.2.0' in read_soup(
        built_site / feature_href.lstrip('/')
    ).get_text(' ', strip=True)
    history_route = '/' + str(Path(relative).parent) + '/releases/'
    assert soup.select_one(f'[data-blog-more] a[href="{history_route}"]')
    assert not soup.select_one(f'[data-blog-story][href="{history_href}"]')
    history = read_soup(built_site / history_route.lstrip('/') / 'index.html')
    assert history.select_one(f'a[href="{history_href}"]')
    history_text = history.get_text(' ', strip=True)
    assert 'v1.4.14' in history_text
    assert 'v1.4.5' in history_text
    assert 'v1.4.3' in history_text
    assert 'v1.4.0' in history_text


@pytest.mark.parametrize(
    ('relative', 'peer', 'guide'),
    (
        (
            'blog/funclip-v2-2-0-moss-speaker-clipping.html',
            '/en/blog/funclip-v2-2-0-moss-speaker-clipping.html',
            '/deploy/moss-transcribe-diarize.html',
        ),
        (
            'en/blog/funclip-v2-2-0-moss-speaker-clipping.html',
            '/blog/funclip-v2-2-0-moss-speaker-clipping.html',
            '/en/deploy/moss-transcribe-diarize.html',
        ),
    ),
)
def test_funclip_v220_blog_builds_with_real_media_and_product_routes(
    built_site, relative, peer, guide
):
    soup = read_soup(built_site / relative)
    assert soup.select_one(f'link[rel="alternate"][href$="{peer}"]')
    image = soup.select_one('article img[src]')
    assert image
    assert (built_site / image['src'].lstrip('/')).is_file()
    assert soup.select_one(f'a[href="{guide}"]')
    assert soup.select_one(
        'a[href="https://github.com/modelscope/FunClip/releases/tag/v2.2.0"]'
    )


@pytest.mark.parametrize('relative', ('benchmarks.html', 'en/benchmarks.html'))
def test_transcript_scoring_uses_local_assets(built_site, relative):
    soup = read_soup(built_site / relative)
    panel = soup.select_one('#score')
    assert panel is not None
    assert panel.select_one('output[aria-live="polite"]')
    assert len(panel.select('textarea[spellcheck="false"]')) == 2
    assert panel.select_one('a[href*="runtime/python/utils/README.md"]')
    for selector, attr in [('script[src*="/scoring."]', 'src'), ('link[href*="/scoring."]', 'href')]:
        url = soup.select_one(selector)[attr]
        assert url.startswith('/assets/') and (built_site / url.lstrip('/')).is_file()


@pytest.mark.parametrize('prefix', ('', 'en/'))
def test_try_online_routes_to_matching_demos_and_source(built_site, prefix):
    home = read_soup(built_site / prefix / 'index.html')
    assert home.select_one(f'.hero-actions a[href="/{prefix}models.html#try-online"]')
    models = read_soup(built_site / prefix / 'models.html')
    section = models.select_one('section#try-online')
    assert 'Hugging Face Spaces' in section.get_text()
    demos = section.select('.audio-demo')
    expected = [
        ('https://huggingface.co/spaces/FunAudioLLM/Fun-ASR-Nano', 'Transcribe', '/go/fun-asr'),
        ('https://huggingface.co/spaces/FunAudioLLM/SenseVoice?demo=emotion', 'Compare both on CPU', '/go/sensevoice'),
        ('https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-instrument', 'Decide with Tiny',
         'https://github.com/QwenAudio/Qwen-Audio-Jev'),
    ]
    assert len(demos) == len(expected)
    for demo, (url, action, repo) in zip(demos, expected):
        assert action in demo.get_text()
        links = demo.select('a[href]')
        assert [a['href'] for a in links] == [url, repo]
        assert all(demo.select_one('.demo-model').get_text() in a['aria-label'] for a in links)
    assert 'Chinese · Fun-ASR-Nano' in demos[0].get_text()
    guide = read_soup(built_site / prefix / 'blog/sensevoice-emotion-language-detection.html')
    comparison = demos[1].select_one('.demo-actions a')['href']
    assert guide.select_one(f'a[href="{comparison}"]')
    assert 'Compare both on CPU' in guide.get_text()
    minimum = '5.17.0 or later' if prefix else '5.17.0 或更高版本'
    assert minimum in models.select_one('[data-native-transformers]').get_text()


@pytest.mark.parametrize('prefix', ('', 'en/'))
def test_gguf_quickstarts_are_self_contained(built_site, prefix):
    page = read_soup(built_site / prefix / 'llama-cpp.html')
    deploy = read_soup(built_site / prefix / 'deploy/llama-cpp.html')
    host = 'huggingface.co' if prefix else 'modelscope.cn'
    for key, executable, weights in (
        ('sensevoice', 'sensevoice', ['sensevoice-small-q8.gguf']),
        ('paraformer', 'paraformer', ['paraformer-q8.gguf']),
        ('nano', 'cli', ['funasr-encoder-f16.gguf', 'qwen3-0.6b-q4km.gguf']),
    ):
        assert deploy.select_one(f'a[href="/{prefix}llama-cpp.html#{key}-cpu"]')
        assert page.select_one(f'h2#{key}-cpu')
        *downloads, run = page.select_one(f'#{key}-example').get_text().splitlines()
        assert [line.split(' -o ')[1] for line in downloads] == [
            *weights, 'fsmn-vad.gguf', 'sample.wav'
        ]
        assert all(line.startswith(f'curl -fL https://{host}/') for line in downloads[:-1])
        encoder = f' --enc {weights[0]}' if key == 'nano' else ''
        assert run == (
            f'./llama-funasr-{executable}{encoder} -m {weights[-1]} '
            '--vad fsmn-vad.gguf -a sample.wav'
        )
        assert page.select_one(f'#{key}-srt').get_text().splitlines() == [
            '(tmp=$(mktemp ./.srt.XXXXXXXX) || exit 1',
            """trap 'rm -f "$tmp"' EXIT""",
            f'{run} --srt > "$tmp" &&',
            f'test -s "$tmp" && ln "$tmp" {key}.srt && cat {key}.srt)',
        ]


@pytest.mark.parametrize(('relative', 'setup'), [
    ('index.html', '/docs/agent-integration.html#http-服务'),
    ('en/index.html', '/en/docs/agent-integration.html#http-server'),
])
def test_home_transcribes_the_player_sample_locally(built_site, relative, setup):
    soup = read_soup(built_site / relative)
    assert soup.select_one('.audio-proof a[href="#transcribe-sample"]')
    sample = soup.select_one('.audio-proof audio')['src']
    section = soup.select_one('#transcribe-sample')
    assert section.select_one(f'a[href="{setup}"]')
    buttons = section.select('button[data-copy-target]')
    start, request = [soup.select_one(b['data-copy-target']).get_text() for b in buttons]
    assert shlex.split(start) == [
        'funasr-server', '--host', '127.0.0.1', '--device', 'cpu',
        '--model', 'sensevoice', '--port', '8000',
    ]
    for endpoint in ('/health', '/v1/models', '/v1/audio/transcriptions'):
        assert f'http://127.0.0.1:8000{endpoint}' in request
    assert f'https://www.funasr.com{sample} |' in request
    assert 'file=@-;filename=sample.wav;type=audio/wav' in request
    assert '-F model=sensevoice' in request
    assert 'meeting.wav' not in request


@pytest.mark.parametrize('prefix', ('', 'en/'))
def test_jev_edited_demo_uses_its_own_question_id(built_site, prefix):
    guide = read_soup(built_site / prefix / 'docs/qwen-audio-jev.html')
    deploy = read_soup(built_site / prefix / 'deploy/qwen-audio-jev.html')
    article = guide.select_one('.docs-article')
    for page in (article, deploy):
        assert 'Run this Tiny decision locally' in page.get_text()
        assert 'request.json' in page.get_text()
    assert article.select_one('a[href="https://github.com/QwenAudio/Qwen-Audio-Jev#try-tiny-on-cpu"]')
    assert 'answers.q1.choice' in deploy.get_text()
    assert 'answers.instrument_family.choice' in deploy.get_text()
    assert 'examples/audios/choice.wav' in deploy.get_text()


@pytest.mark.parametrize('prefix', ('', 'en/'))
def test_deployment_shortcuts_reach_runnable_examples(built_site, prefix):
    overview = read_soup(built_site / prefix / 'deploy/index.html')
    intro = overview.select_one('.page-intro')
    browser = 'https://www.funasr.com/tools/sensevoice/' + ('' if prefix else '?lang=zh')
    assert intro.select_one(f'a[href="{browser}"]')
    for term in ('SenseVoice', '256 MB', '32 MB', '5 minutes' if prefix else '5 分钟'):
        assert term in intro.get_text()
    for runtime, sample in (('openai-api', '/v1/audio/transcriptions'), ('realtime', '--mode 2pass')):
        route = f'{prefix}deploy/{runtime}.html'
        assert intro.select_one(f'a[href="/{route}#commands"]')
        guide = read_soup(built_site / route)
        assert guide.select_one(f'#commands #{runtime}-install-1')
        assert guide.select_one(f'#commands #{runtime}-launch-1')
        assert sample in guide.select_one(f'#{runtime}-smoke-1').get_text()


@pytest.mark.parametrize(('prefix', 'query'), [('', 'windows 字幕'), ('en/', 'windows subtitles')])
def test_windows_subtitles_download(built_site, prefix, query):
    release = 'https://github.com/modelscope/FunASR/releases/download/windows-subtitles-v1.0.0/'
    for path in ('deploy/index.html', 'deploy/llama-cpp.html', 'docs/deployment-matrix.html'):
        page = read_soup(built_site / prefix / path)
        links = page.select(f'a[href="{release}FunASR-windows-x64.zip"]')
        assert len(links) == 1, path
        block = links[0].find_parent(['section', 'tr'])
        assert block.select_one(f'a[href="{release}SHA256SUMS"]')
        text = block.get_text(' ', strip=True)
        for term in ('Windows 10/11 x64', '.NET Framework 4.8', 'Python', 'SRT',
                     'FunASR.exe', 'SenseVoiceSmall Q8', 'FSMN-VAD'):
            assert term in text, path
    language = 'en' if prefix else 'zh'
    pages = json.loads((built_site / f'search-{language}.json').read_text())
    assert query in next(row for row in pages if row['url'] == f'/{prefix}deploy/llama-cpp.html')['start_for']


@pytest.mark.parametrize(('lang', 'prefix', 'query'), [('zh', '', '语音大模型入门'), ('en', 'en/', 'speech models')])
def test_speech_course_navigation_and_audio(built_site, lang, prefix, query):
    directory = prefix + 'blog/speech-30-days/'
    url = '/' + directory
    home = read_soup(built_site / prefix / 'blog/index.html')
    assert home.select_one(f'a[href="{url}"]')
    for path, selector in [('index.html', '.knowledge-entry'), ('docs/index.html', '.docs-body')]:
        section = read_soup(built_site / prefix / path).select_one(selector)
        assert section.select_one(f'a[href="{url}"]')
        assert section.select_one(f'a[href="{url}day-01.html"]')
    index = read_soup(built_site / directory / 'index.html')
    rows = index.select('li[data-day]')
    assert [int(row['data-day']) for row in rows] == list(range(1, 31))
    live = [row.select_one('a') for row in rows if row.select_one('a')]
    assert live
    assert '滨海新区' not in index.select_one('.cover-plot').get_text()
    sitemap = (built_site / 'sitemap.xml').read_text()
    results = json.loads((built_site / f'search-{lang}.json').read_text())
    assert [r['url'] for r in results if query in r.get('start_for', [])] == [url]
    for number, link in enumerate(live, start=1):
        page = f'{url}day-{number:02d}.html'
        assert link['href'] == page
        lesson = read_soup(built_site / page[1:])
        assert lesson.select_one(f'a[href="{url}"]')
        assert len(lesson.select('h1')) == 1
        assert 'https://www.funasr.com' + page in sitemap
        assert page in {r['url'] for r in results}
        assert lesson.select_one('figure figcaption')
        assert lesson.select_one('link[rel="alternate"][hreflang]')
    sample = read_soup(built_site / directory / 'day-01.html')
    audio = sample.select_one('audio#lesson-audio[controls]')
    assert audio['src'] == sample.select_one('a[download="funasr-sample.wav"]')['href']
    assert (built_site / audio['src'].lstrip('/')).read_bytes() == (
        SITE_ROOT.parents[1] / 'runtime/llama.cpp/tests/sample.wav'
    ).read_bytes()
    assert sample.select_one('#wave-progress')
    help_text = sample.select_one('#sample-help').get_text()
    assert ('重试示例' if lang == 'zh' else 'Retry sample') in help_text
    assert sample.select_one('a[download]')['download'] in help_text
    assert sample.select_one('button#listen-again')
    assert '我想问我在滨海新区有房。' in sample.select_one('details#reveal').get_text()
    assert sample.select_one('#run-model')['href'] == (
        'https://www.funasr.com/tools/sensevoice/' + ('?lang=zh' if lang == 'zh' else '')
    )
