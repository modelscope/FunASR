"""Build the dependency-free FunASR product site."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from legacy import normalize_document
from registry import load_registry, validate_registry
from selector import MATCH_WEIGHTS
from blog import load_blog, blog_views
from documentation import load_catalogue, doc_route, render_source, write_search_indexes


SITE_ROOT = Path(__file__).resolve().parent
BASE_URL = 'https://www.funasr.com'
GITHUB_REPOSITORY_URL = 'https://github.com/modelscope/FunASR'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def route_path(output_dir: Path, route: str) -> Path:
    if route == '/':
        return output_dir / 'index.html'
    if route.endswith('/'):
        return output_dir / route.lstrip('/') / 'index.html'
    return output_dir / route.lstrip('/')


def canonical_url(route: str) -> str:
    return f'{BASE_URL}{route}'


def legacy_route(relative: Path) -> str:
    """Convert a legacy HTML path to its public route."""
    route = f'/{relative.as_posix()}'
    if relative.name == 'index.html':
        route = route[:-len('index.html')]
    return route


def _write_sitemap(stage: Path, last_modified_by_route: dict[str, str]) -> None:
    routes: set[str] = set()
    for page in sorted(stage.rglob('*.html')):
        if page.name == '404.html':
            continue
        soup = BeautifulSoup(page.read_text(encoding='utf-8'), 'html.parser')
        canonical = soup.select_one('link[rel="canonical"][href]')
        if canonical is None:
            continue
        href = str(canonical['href'])
        if not href.startswith(BASE_URL):
            continue
        route = href[len(BASE_URL):] or '/'
        routes.add(route)

    ET.register_namespace('', 'http://www.sitemaps.org/schemas/sitemap/0.9')
    urlset = ET.Element('{http://www.sitemaps.org/schemas/sitemap/0.9}urlset')
    for route in sorted(routes):
        url = ET.SubElement(urlset, '{http://www.sitemaps.org/schemas/sitemap/0.9}url')
        location = ET.SubElement(url, '{http://www.sitemaps.org/schemas/sitemap/0.9}loc')
        location.text = canonical_url(route)
        if last_modified := last_modified_by_route.get(route):
            modified = ET.SubElement(
                url, '{http://www.sitemaps.org/schemas/sitemap/0.9}lastmod'
            )
            modified.text = last_modified
    ET.indent(urlset, space='  ')
    tree = ET.ElementTree(urlset)
    tree.write(stage / 'sitemap.xml', encoding='utf-8', xml_declaration=True)


# Paths explicitly allowed for local downloads in rendered Markdown guides.
GUIDE_DOWNLOADS = {
    'web-pages/product-site/assets/workflows/xinference_srt.py': 'workflows/xinference_srt.py',
    'web-pages/product-site/assets/workflows/chapters.srt': 'workflows/chapters.srt',
    'examples/qwen_audio_jev/pipecat_turn.py': 'examples/pipecat_turn.py',
    'examples/openai_api/funasr-transcription.mjs': 'examples/funasr-transcription.mjs',
    'examples/openai_api/funasr-stt.yaml': 'workflows/funasr-stt.yaml',
    'examples/openai_api/openmaic.yml': 'workflows/openmaic.yml',
    'examples/openai_api/autogpt-frontend.yaml': 'workflows/autogpt-frontend.yaml',
    'examples/openai_api/autogpt.yaml': 'workflows/autogpt.yaml',
    'examples/langflow/funasr-langflow.json': 'workflows/funasr-langflow.json',
    'examples/openai_api/n8n-transcribe.json': 'workflows/n8n-transcribe.json',
    'web-pages/product-site/assets/workflows/n8n-turn.json': 'workflows/n8n-turn.json',
    'web-pages/product-site/assets/audio/speech-sample.wav': 'audio/speech-sample.wav',
}


_PLUGINS = {
    'funasr-speechrecognition': ('speech_recognition', 'funasr_recognizer.py'),
    'markitdown-funasr': ('markitdown', 'markitdown_funasr.py'),
}


def _write_example_zip(stage: Path, package: str, files: dict[str, Path], *, at_root=False) -> Path:
    destination = stage / f'assets/downloads/{package}.zip'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'w') as archive:
        for name, source in files.items():
            entry = zipfile.ZipInfo(name if at_root else f'{package}/{name}')
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, source.read_bytes())
    return destination


def _write_cpu_starter(stage: Path) -> Path:
    repo = SITE_ROOT.parents[1]
    runtime = repo / 'runtime/llama.cpp'
    return _write_example_zip(stage, 'funasr-cpu', {
        'transcribe.sh': runtime / 'transcribe.sh',
        'server/funasr_gguf_server.py': runtime / 'server/funasr_gguf_server.py',
        'README.md': runtime / 'cpu-starter.md',
        'sample.wav': runtime / 'tests/sample.wav',
        'LICENSE': repo / 'LICENSE',
    })


def _write_plugin_zip(stage: Path, package: str) -> Path:
    """Publish the two plugin sources without local timestamps or build artifacts."""
    folder, module = _PLUGINS[package]
    source = SITE_ROOT.parents[1] / 'examples' / folder
    destination = stage / f'assets/downloads/{package}.zip'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'w') as archive:
        for name in ('pyproject.toml', module):
            entry = zipfile.ZipInfo(f'{package}/{name}')
            entry.create_system = 3  # Unix file mode, also when building on Windows.
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, (source / name).read_bytes())
    return destination


def _copy_hashed_assets(stage: Path) -> tuple[dict[str, str], dict[str, str]]:
    urls: dict[str, str] = {}
    hashes: dict[str, str] = {}
    source_root = SITE_ROOT / 'assets'
    sources = {
        path.relative_to(source_root): path for path in source_root.rglob('*') if path.is_file()
    }
    for source, key in GUIDE_DOWNLOADS.items():
        sources[Path(key)] = SITE_ROOT.parents[1] / source
    # The root favicon is a PNG. Keep its fallback URL and publish a cacheable PNG alias.
    sources[Path('audio/gguf-sample.wav')] = SITE_ROOT.parents[1] / 'runtime/llama.cpp/tests/sample.wav'
    sources[Path('favicon.png')] = SITE_ROOT / 'legacy/favicon.ico'
    for relative, source in sorted(sources.items()):
        digest = sha256(source)
        destination_name = f'{relative.stem}.{digest[:12]}{relative.suffix}'
        destination_relative = relative.with_name(destination_name)
        destination = stage / 'assets' / destination_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        key = relative.as_posix()
        url = f'/assets/{destination_relative.as_posix()}'
        urls[key] = url
        hashes[url] = digest
    return urls, hashes


def _navigation(data: dict[str, Any], language: str) -> list[dict[str, str]]:
    suffix = 'zh' if language == 'zh' else 'en'
    return [
        {
            'id': item['id'],
            'label': item[language],
            'href': item[f'href_{suffix}'],
        }
        for item in data['items']
    ]


def _page_context(
    *,
    language: str,
    route: str,
    peer_route: str,
    title: str,
    description: str,
    date_modified: str,
    navigation: dict[str, Any],
    assets: dict[str, str],
) -> dict[str, Any]:
    return {
        'language': language,
        'html_language': 'zh-CN' if language == 'zh' else 'en',
        'route': route,
        'peer_route': peer_route,
        'canonical': canonical_url(route),
        'peer_canonical': canonical_url(peer_route),
        'title': title,
        'description': description,
        'date_modified': date_modified,
        'navigation': _navigation(navigation, language),
        'assets': assets,
        'github_repository_url': GITHUB_REPOSITORY_URL,
        'github_url': '/go/github',
        'docs_url': '/docs/' if language == 'zh' else '/en/docs/',
        'releases_url': '/go/releases',
    }


def lesson_waveform(filename: Path) -> tuple[list[int], tuple[int, ...]]:
    """Return the 25 ms overview and a close-up around the largest sample."""
    import struct
    import wave

    with wave.open(str(filename), 'rb') as audio:
        if audio.getparams()[:4] != (1, 2, 16_000, 96_000):
            raise ValueError('Expected the six-second mono PCM16 lesson recording')
        samples = struct.unpack('<96000h', audio.readframes(96_000))
    peaks = [max(map(abs, samples[i:i + 400])) for i in range(0, len(samples), 400)]
    maximum = max(peaks)
    if not maximum:
        raise ValueError('Empty lesson recording')
    center = max(range(len(samples)), key=lambda i: abs(samples[i]))
    overview = [max(1, round(60 * peak / maximum)) for peak in peaks]
    return overview, samples[center - 200:center + 200]


def course_pages(course: dict, language: str):
    """Only link consecutive lessons that have actually been published."""
    zh = language == 'zh'
    dates = course['published']
    units = course['units']
    if len(units) != 6 or any(len(unit['days']) != 5 for unit in units):
        raise ValueError('Expected six units of five lessons')
    if not 1 <= len(dates) <= 30 or sorted(set(dates)) != dates:
        raise ValueError('Invalid lesson publication dates')
    base = '/blog/speech-30-days/'
    title = '30 天入门语音大模型' if zh else 'Speech models in 30 days'
    yield base, title, (
        '从听懂一段录音开始，逐步掌握转写、说话人区分、实时字幕、微调和评测，最后交付一份访谈字幕。'
        if zh else 'Start with a recording. Learn transcription, speaker turns, live captions, fine-tuning and evaluation, then subtitle an interview.'
    ), dates[-1], 0
    for day, published in enumerate(dates, 1):
        lesson = units[(day - 1) // 5]['days'][(day - 1) % 5]
        yield base + f'day-{day:02d}.html', lesson[language], lesson['summary'][language], published, day


def _selector_payload(entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'weights': MATCH_WEIGHTS,
        'entries': [
            {
                'id': entry['id'],
                'routes': entry['routes'],
                'rank': entry['selector_rank'],
                'workloads': entry['workloads'],
                'hardware': entry['hardware'],
                'priorities': entry['priorities'],
                'name': {
                    language: entry['translations'][language]['name']
                    for language in ('zh', 'en')
                },
                'reason': {
                    language: entry['translations'][language]['selection_reason']
                    for language in ('zh', 'en')
                },
                'limitation': {
                    language: entry['translations'][language]['primary_limitation']
                    for language in ('zh', 'en')
                },
            }
            for entry in entries
            if entry.get('selectable', True)
        ],
    }


def _render_page(
    environment: Environment,
    template_name: str,
    destination: Path,
    context: dict[str, Any],
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    rendered = environment.get_template(template_name).render(**context)
    destination.write_text(rendered.rstrip() + '\n', encoding='utf-8')


def build(output_dir: Path) -> dict[str, Any]:
    """Build a complete product-site directory and return its manifest."""
    output_dir = Path(output_dir).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.funasr-product-build-', dir=output_dir.parent))
    try:
        legacy = SITE_ROOT / 'legacy'
        if legacy.is_dir():
            shutil.copytree(legacy, stage, dirs_exist_ok=True)
            for source in sorted(legacy.rglob('*.html')):
                html = source.read_text(encoding='utf-8')
                if not BeautifulSoup(html, 'html.parser').select_one('nav.nav'):
                    continue
                relative = source.relative_to(legacy)
                language = 'en' if relative.parts[0] == 'en' else 'zh'
                destination = stage / relative
                destination.write_text(
                    normalize_document(html, legacy_route(relative), language),
                    encoding='utf-8',
                )

        registry = load_registry(SITE_ROOT / 'data' / 'deployments.json')
        errors = validate_registry(registry)
        if errors:
            raise ValueError('invalid deployment registry:\n' + '\n'.join(errors))
        navigation = json.loads(
            (SITE_ROOT / 'data' / 'navigation.json').read_text(encoding='utf-8')
        )
        assets, asset_hashes = _copy_hashed_assets(stage)
        for package in _PLUGINS:
            plugin = _write_plugin_zip(stage, package)
            asset_hashes['/' + plugin.relative_to(stage).as_posix()] = sha256(plugin)
        repo = SITE_ROOT.parents[1]
        # yt-dlp discovers the namespace directly at the root of the ZIP.
        module = 'yt_dlp_plugins/postprocessor/funasr.py'
        captions = _write_example_zip(stage, 'funasr-yt-dlp', {
            module: repo / 'integrations/yt-dlp' / module,
            'LICENSE': repo / 'LICENSE',
        }, at_root=True)
        asset_hashes['/' + captions.relative_to(stage).as_posix()] = sha256(captions)
        onnx_dir = repo / 'runtime/python/onnxruntime'
        vad = _write_example_zip(stage, 'funasr-vad', {
            'demo_vad_online.py': onnx_dir / 'demo_vad_online.py',
            'demo_vad_offline.py': onnx_dir / 'demo_vad_offline.py',
            '_vad_demo.py': onnx_dir / '_vad_demo.py',
            'LICENSE': repo / 'LICENSE',
        })
        vad_url = '/' + vad.relative_to(stage).as_posix()
        asset_hashes[vad_url] = sha256(vad)
        comparison = _write_example_zip(stage, 'compare-asr', {
            'compare_asr.py': repo / 'examples/compare_asr.py',
            'sample.wav': SITE_ROOT / 'assets/audio/speech-sample.wav',
            'AUDIO.md': SITE_ROOT / 'assets/audio/README.md',
            'LICENSE': repo / 'LICENSE',
        })
        comparison_url = '/' + comparison.relative_to(stage).as_posix()
        asset_hashes[comparison_url] = sha256(comparison)
        cpu_starter = _write_cpu_starter(stage)
        cpu_sha256 = sha256(cpu_starter)
        asset_hashes['/' + cpu_starter.relative_to(stage).as_posix()] = cpu_sha256
        environment = Environment(
            loader=FileSystemLoader(SITE_ROOT / 'templates'),
            autoescape=select_autoescape(('html', 'xml')),
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        pages: list[dict[str, str]] = []
        language_copy = {
            'zh': {
                'home_title': 'FunASR - 可私有化部署的语音智能基础设施',
                'home_description': '选择适合 GPU 高吞吐、实时流式、OpenAI 兼容 API、CPU 与边缘设备的 FunASR 部署方案。',
                'deploy_title': '部署中心 - FunASR',
                'deploy_description': '按工作负载、硬件和优先级选择可验证的 FunASR 工业部署路径。',
                'detail_suffix': '工业部署 - FunASR',
                'benchmarks_title': '可复现实测 - FunASR',
                'benchmarks_description': '在浏览器本地计算词错率 WER 和字符错误率 CER，核对 FunASR 实测结果的硬件、音频、计时口径和适用限制。',
                'not_found_title': '页面未找到 - FunASR',
                'not_found_description': '返回 FunASR 部署中心、文档或首页。',
            },
            'en': {
                'home_title': 'FunASR - Private-deployment speech infrastructure',
                'home_description': 'Choose a verified FunASR path for GPU throughput, realtime streaming, OpenAI-compatible APIs, CPUs, and edge devices.',
                'deploy_title': 'Deployment center - FunASR',
                'deploy_description': 'Choose an evidence-backed FunASR production path by workload, hardware, and priority.',
                'detail_suffix': 'industrial deployment - FunASR',
                'benchmarks_title': 'Reproducible measurements - FunASR',
                'benchmarks_description': 'Calculate word error rate (WER) and character error rate (CER) locally. Review hardware, audio, timing and limits for FunASR benchmarks.',
                'not_found_title': 'Page not found - FunASR',
                'not_found_description': 'Return to the FunASR deployment center, documentation, or home page.',
            },
        }
        selector_payload = _selector_payload(registry['deployments'])

        for language, route, peer_route in (
            ('zh', '/', '/en/'),
            ('en', '/en/', '/'),
        ):
            context = _page_context(
                language=language,
                route=route,
                peer_route=peer_route,
                title=language_copy[language]['home_title'],
                description=language_copy[language]['home_description'],
                date_modified=registry['verified'],
                navigation=navigation,
                assets=assets,
            )
            context.update({
                'deployments': registry['deployments'],
                'selector_payload': selector_payload,
                'verified': registry['verified'],
            })
            _render_page(environment, 'home.html', route_path(stage, route), context)
            pages.append({
                'route': route,
                'language': language,
                'canonical': context['canonical'],
                'hreflang': context['peer_canonical'],
            })

        latest_check = max(entry['tested']['verified'] for entry in registry['deployments'])
        for language, route, peer_route in (
            ('zh', '/deploy/', '/en/deploy/'),
            ('en', '/en/deploy/', '/deploy/'),
        ):
            context = _page_context(
                language=language,
                route=route,
                peer_route=peer_route,
                title=language_copy[language]['deploy_title'],
                description=language_copy[language]['deploy_description'],
                date_modified=latest_check,
                navigation=navigation,
                assets=assets,
            )
            context.update({'deployments': registry['deployments'], 'verified': latest_check})
            _render_page(environment, 'deploy-index.html', route_path(stage, route), context)
            pages.append({
                'route': route,
                'language': language,
                'canonical': context['canonical'],
                'hreflang': context['peer_canonical'],
            })

        for entry in registry['deployments']:
            for language in ('zh', 'en'):
                route = entry['routes'][language]
                peer_language = 'en' if language == 'zh' else 'zh'
                peer_route = entry['routes'][peer_language]
                translation = entry['translations'][language]
                context = _page_context(
                    language=language,
                    route=route,
                    peer_route=peer_route,
                    title=f"{translation['name']} - {language_copy[language]['detail_suffix']}",
                    description=translation['summary'],
                    date_modified=entry['tested']['verified'],
                    navigation=navigation,
                    assets=assets,
                )
                context.update({'entry': entry, 'verified': registry['verified'], 'cpu_sha256': cpu_sha256})
                _render_page(
                    environment,
                    'deploy-detail.html',
                    route_path(stage, route),
                    context,
                )
                pages.append({
                    'route': route,
                    'language': language,
                    'canonical': context['canonical'],
                    'hreflang': context['peer_canonical'],
                })

        for language, route, peer_route in (
            ('zh', '/benchmarks.html', '/en/benchmarks.html'),
            ('en', '/en/benchmarks.html', '/benchmarks.html'),
        ):
            benchmarks = []
            for entry in registry['deployments']:
                for record in entry['benchmarks']:
                    localized_record = dict(record)
                    localized_record['deployment_id'] = entry['id']
                    localized_record['deployment_name'] = entry['translations'][language]['name']
                    localized_record['deployment_route'] = entry['routes'][language]
                    benchmarks.append(localized_record)
            context = _page_context(
                language=language,
                route=route,
                peer_route=peer_route,
                title=language_copy[language]['benchmarks_title'],
                description=language_copy[language]['benchmarks_description'],
                date_modified=registry['verified'],
                navigation=navigation,
                assets=assets,
            )
            context.update({'benchmarks': benchmarks, 'verified': registry['verified']})
            _render_page(environment, 'benchmarks.html', route_path(stage, route), context)
            pages.append({
                'route': route,
                'language': language,
                'canonical': context['canonical'],
                'hreflang': context['peer_canonical'],
            })

        context = _page_context(
            language='zh',
            route='/404.html',
            peer_route='/en/deploy/',
            title=language_copy['zh']['not_found_title'],
            description=language_copy['zh']['not_found_description'],
            date_modified=registry['verified'],
            navigation=navigation,
            assets=assets,
        )
        _render_page(environment, '404.html', route_path(stage, '/404.html'), context)
        pages.append({
            'route': '/404.html',
            'language': 'zh',
            'canonical': context['canonical'],
            'hreflang': context['peer_canonical'],
        })

        catalogue = load_catalogue()
        downloads = {source: assets[key] for source, key in GUIDE_DOWNLOADS.items()}
        downloads['https://www.funasr.com' + comparison_url] = comparison_url
        downloads['https://www.funasr.com' + vad_url] = vad_url
        # The standalone Jev README points to the same NSynth recording as the page player.
        downloads['https://raw.githubusercontent.com/QwenAudio/Qwen-Audio-Jev/main/examples/audios/choice.wav'] = (
            assets['audio/jev-instrument.wav']
        )
        for language in ('zh', 'en'):
            prefix = '/en' if language == 'en' else ''
            peer_prefix = '' if language == 'en' else '/en'
            for index, entry in enumerate([None, *catalogue['pages']]):
                route = f'{prefix}/docs/' if entry is None else doc_route(entry['slug'], language)
                peer = f'{peer_prefix}/docs/' if entry is None else doc_route(entry['slug'], 'en' if language == 'zh' else 'zh')
                page_title = entry[language] if entry else ('文档中心' if language == 'zh' else 'Documentation')
                context = _page_context(
                    language=language, route=route, peer_route=peer,
                    title=f'{page_title} - FunASR', description=page_title,
                    date_modified=registry['verified'], navigation=navigation, assets=assets,
                )
                context.update({'catalogue': catalogue, 'doc_entry': entry})
                if entry:
                    context.update(render_source(entry, language, catalogue, downloads=downloads))
                    context['previous'] = catalogue['pages'][index - 2] if index > 1 else None
                    context['following'] = catalogue['pages'][index] if index < len(catalogue['pages']) else None
                _render_page(environment, 'docs.html', route_path(stage, route), context)
                pages.append({'route': route, 'language': language, 'canonical': context['canonical'], 'hreflang': context['peer_canonical']})

        # Reskin old article shells without maintaining another copy of their content.
        for path in sorted(stage.rglob('*.html')):
            soup = BeautifulSoup(path.read_text(encoding='utf-8'), 'html.parser')
            old_nav = soup.select_one('nav[data-product-navigation]')
            if old_nav is None and soup.select_one('body[data-route]'):
                continue  # Already rendered by base.html.

            # Standalone recording tools also need the same icon, but keep their own UI.
            for icon in soup.select('link[rel~="icon" i]'):
                icon.decompose()
            soup.head.append(soup.new_tag('link', rel='icon', type='image/png', href=assets['favicon.png']))
            if old_nav is None:
                path.write_text(str(soup), encoding='utf-8')
                continue
            relative = path.relative_to(stage)
            language = 'en' if relative.parts[0] == 'en' else 'zh'
            route = legacy_route(relative)
            peer = route[3:] if language == 'en' else f'/en{route}'
            context = _page_context(language=language, route=route, peer_route=peer,
                title='', description='', date_modified=registry['verified'], navigation=navigation, assets=assets)
            shell = BeautifulSoup(environment.get_template('base.html').render(**context), 'html.parser')
            old_nav.replace_with(shell.select_one('.site-header'))
            soup.body['data-language'] = language
            soup.body['data-route'] = route
            soup.body['data-copy-icon'] = assets['lucide/copy.svg']
            if relative.as_posix() in ('models.html', 'en/models.html'):
                fragment = BeautifulSoup(
                    environment.get_template('compare-asr.html').render(**context), 'html.parser'
                )
                soup.head.append(fragment.style.extract())
                soup.select_one('#try-online').insert_before(fragment)
            for tag, attr in (('audio', 'src'), ('a', 'href')):
                for key in ('audio/speech-sample.wav', 'audio/gguf-sample.wav'):
                    for node in soup.select(f'{tag}[{attr}="/assets/{key}"]'):
                        node[attr] = assets[key]
            for example in soup.select('pre[data-model-sample]'):
                example.string = example.get_text().replace(
                    '/assets/audio/speech-sample.wav', assets['audio/speech-sample.wav']
                )
            soup.body['class'] = list(soup.body.get('class', [])) + ['legacy-page']
            for href in (assets['css/site.css'], assets['css/experience.css']):
                link = soup.new_tag('link', rel='stylesheet', href=href)
                soup.head.append(link)
            for src in (assets['js/site.js'], assets['js/experience.js']):
                script = soup.new_tag('script', src=src, defer=True)
                soup.body.append(script)
            footer = soup.find('footer')
            if footer:
                footer.replace_with(shell.select_one('.site-footer'))
            # Article content and ids are untouched; tables gain a scroll container.
            for table in soup.select('article table'):
                wrapper = soup.new_tag('div', attrs={'class': 'table-wrap'})
                table.wrap(wrapper)
            path.write_text(str(soup), encoding='utf-8')

        blog_data = load_blog(SITE_ROOT)
        for language in ('zh', 'en'):
            for view in blog_views(blog_data, language, SITE_ROOT):
                context = _page_context(
                    language=language, route=view['route'], peer_route=view['peer_route'],
                    title=view['heading'] + ' - FunASR', description=view['description'],
                    date_modified=registry['verified'], navigation=navigation, assets=assets,
                )
                context['blog'] = view
                _render_page(environment, 'blog.html', route_path(stage, view['route']), context)
                pages.append({'route': view['route'], 'language': language,
                    'canonical': context['canonical'], 'hreflang': context['peer_canonical']})

        last_modified_by_route = {
            entry['routes'][language]: entry['tested']['verified']
            for entry in registry['deployments']
            for language in ('zh', 'en')
        }
        course = json.loads((SITE_ROOT / 'data/speech-course.json').read_text(encoding='utf-8'))
        peaks, pcm = lesson_waveform(repo / 'runtime/llama.cpp/tests/sample.wav')
        for language in ('zh', 'en'):
            prefix, other = ('', '/en') if language == 'zh' else ('/en', '')
            for path, title, description, published, day in course_pages(course, language):
                route = prefix + path
                context = _page_context(
                    language=language, route=route, peer_route=other + path,
                    title=title + ' - FunASR', description=description,
                    date_modified=published, navigation=navigation, assets=assets,
                )
                context.update(course=course, peaks=peaks, pcm=pcm, day=day, heading=title,
                               prefix=prefix, base=prefix + '/blog/speech-30-days/')
                _render_page(environment, 'course/index.html', route_path(stage, route), context)
                pages.append({'route': route, 'language': language,
                              'canonical': context['canonical'], 'hreflang': context['peer_canonical']})
                last_modified_by_route[route] = published
        write_search_indexes(stage)
        _write_sitemap(stage, last_modified_by_route)

        manifest = {
            'schema_version': 1,
            'verified': registry['verified'],
            'pages': pages,
            'assets': dict(sorted(asset_hashes.items())),
        }
        (stage / 'deployment-manifest.json').write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )

        if output_dir.exists():
            shutil.rmtree(output_dir)
        stage.replace(output_dir)
        return manifest
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = build(args.output)
    print(f"built {len(manifest['pages'])} product pages in {args.output}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
