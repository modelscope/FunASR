"""Render the documentation catalogue from repository-owned Markdown sources."""

from __future__ import annotations

import json
import posixpath
import re
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from bs4 import BeautifulSoup
from markdown import Markdown

SITE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SITE_ROOT.parents[1]
GITHUB = 'https://github.com/modelscope/FunASR/blob/main/'
RAW = 'https://raw.githubusercontent.com/modelscope/FunASR/main/'


def source_slug(value: str, separator: str) -> str:
    """Preserve Unicode and repeated spaces used by source Markdown fragments."""
    return re.sub(r'[^\w\- ]', '', value.lower()).replace(' ', separator)


def load_catalogue() -> dict:
    catalogue = json.loads((SITE_ROOT / 'data/documentation.json').read_text())
    groups = [group['id'] for group in catalogue['groups']]
    slugs = [entry['slug'] for entry in catalogue['pages']]
    if len(set(groups)) != len(groups) or len(set(slugs)) != len(slugs):
        raise ValueError('Duplicate documentation group or slug')
    for entry in catalogue['pages']:
        if entry['group'] not in groups or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', entry['slug']):
            raise ValueError(f'Invalid documentation entry: {entry["slug"]}')
        for language in ('zh', 'en'):
            path = (REPO_ROOT / entry[f'source_{language}']).resolve()
            if not path.is_relative_to(REPO_ROOT) or not path.is_file():
                raise ValueError(f'Missing documentation source: {path}')
    routes, sources = set(), set()
    for entry in catalogue.get('localized_pages', []):
        language, route, relative = entry['language'], entry['route'], entry['source']
        path = (REPO_ROOT / relative).resolve()
        if (language not in ('ja', 'ko') or
                not re.fullmatch(rf'{re.escape(language)}/[a-z0-9-]+\.html', route) or
                route in routes or path in sources or
                not path.is_relative_to(REPO_ROOT) or not path.is_file()):
            raise ValueError(f'Invalid localized documentation owner: {route}')
        routes.add(route)
        sources.add(path)
    return catalogue


def doc_route(slug: str, language: str) -> str:
    return f'/{"en/" if language == "en" else ""}docs/{slug}.html'


def render_source(
    entry: dict, language: str, catalogue: dict, *,
    extra_routes: dict | None = None, downloads: dict | None = None,
) -> dict:
    relative = entry[f'source_{language}']
    parser = Markdown(extensions=['extra', 'toc', 'sane_lists'],
                      extension_configs={'toc': {'slugify': source_slug}})
    soup = BeautifulSoup(parser.convert((REPO_ROOT / relative).read_text()), 'html.parser')
    local_routes = {}
    variants = ('en', 'zh') if language == 'zh' else ('zh', 'en')
    for variant in variants:
        for page in catalogue['pages']:
            local_routes[page[f'source_{variant}']] = doc_route(page['slug'], variant)
    local_routes.update(extra_routes or {})
    for element, attr in [('a', 'href'), ('img', 'src')]:
        for node in soup.select(f'{element}[{attr}]'):
            value = str(node[attr])
            parsed = urlsplit(value)
            # Canonical deployment and model links must also work in an offline preview of the site.
            if (
                element == 'a' and parsed.scheme == 'https' and parsed.netloc == 'www.funasr.com'
                and (parsed.path.startswith(('/deploy/', '/en/deploy/'))
                     or parsed.path in ('/models.html', '/en/models.html'))
            ):
                node[attr] = urlunsplit(('', '', parsed.path, parsed.query, parsed.fragment))
                continue
            if element == 'a' and parsed.scheme == 'https' and downloads and value in downloads:
                node[attr] = downloads[value]
                node['download'] = posixpath.basename(parsed.path)
                continue
            if parsed.scheme or parsed.netloc or not parsed.path or parsed.path.startswith('/'):
                continue
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(relative), unquote(parsed.path)))
            if resolved.startswith('../'):
                raise ValueError(f'Documentation link escapes repository: {relative}: {value}')
            if element == 'a' and downloads and resolved in downloads:
                node[attr] = downloads[resolved]
                node['download'] = posixpath.basename(resolved)
                continue
            destination = local_routes.get(resolved) if element == 'a' else None
            if destination is None:
                destination = (RAW if element == 'img' else GITHUB) + quote(resolved, safe='/')
            node[attr] = urlunsplit((*urlsplit(destination)[:3], parsed.query, parsed.fragment))
    heading = soup.find('h1')
    if heading:
        # Keep source anchor names when the document title is moved into the shell.
        heading.name = 'div'
        heading['class'] = ['source-title-anchor']
        heading.clear()
    for index, code in enumerate(soup.select('pre')):
        code['id'] = code.get('id', f'code-{index}')
    return {
        'content_html': str(soup),
        'toc_html': parser.toc,
        'source_url': GITHUB + quote(relative, safe='/'),
        'source_english_only': language == 'zh' and relative == entry['source_en'],
    }


# Only a complete query can select a starting page. Keep the language
# prefix and the destination URL on the existing canonical index entry.
SEARCH_STARTS = {
    '/models.html': [
        'sensevoice web', 'sensevoice-web', 'sensevoice captions', 'video captions',
        'edit subtitles', 'video subtitles', '视频字幕', '字幕校对', '字幕预览', 'sensevoice 视频字幕',
        'stereo call', 'stereo transcription', 'split channels', '分声道转写', '双声道录音', '双声道通话',
        'jev listening', 'jev 试听',
    ],
    '/docs/turn-detection.html': [
        'turn detection', 'turn completion', 'turn-taking', 'turn taking', 'end-of-turn',
        'end of turn', 'end of turn detection', 'end-of-turn detection', 'turn detector',
        'jev turn completion', 'qwen-audio-jev turn completion', 'jev turn detection',
        '话轮', '话轮检测', '话轮结束', '话轮结束检测', '话轮试听', '轮次检测',
        'jev 话轮', '说完了吗', '说完了吗？', '接话', '语音接话', '语音助手接话',
    ],
    '/docs/quickstart.html': ['funasr'],
    '/docs/sensevoice-offline.html': [
        'sensevoice offline', 'sensevoice-offline', 'sensevoice offline download', 'sensevoice offline zip',
        'offline transcription', 'offline subtitles', 'offline download', 'download sensevoice offline',
        'sensevoice 离线', 'sensevoice 离线版', 'sensevoice 离线版下载', 'sensevoice离线版', 'sensevoice离线版下载',
        '离线版下载', '离线下载', '离线转写', '离线字幕', '离线包',
    ],
    '/docs/javascript.html': [
        'vercel ai sdk', 'ai sdk', 'ai sdk transcription', 'ai sdk 转写',
        'vercel ai sdk 转写', 'funasrtranscription',
    ],
    '/docs/http-server.html': [
        'srt api', 'vtt api', 'webvtt api', 'subtitle api', 'response_format', '字幕接口', '字幕下载',
    ],
    '/docs/command-line.html': [
        'mp4 to srt', 'mp4 subtitles',
        'mp4 转 srt', 'mp4转字幕', '视频转字幕',
        'webvtt', 'vtt', 'webvtt subtitles', 'browser subtitles', '网页字幕', '浏览器字幕',
        'speaker subtitles', 'interview subtitles', 'speaker labels', '--speakers',
        'stereo subtitles', 'call subtitles', '--split-channels', 'left and right channels',
        '双声道字幕', '分轨字幕', '通话字幕', '左右声道字幕',
        '说话人字幕', '双人访谈', '访谈字幕', '说话人编号',
    ],
    '/docs/python-api.html': [
        'merge_vad', 'merge_max_gap_s', 'nano missing speech', 'nano 漏句', '长停顿漏句',
    ],
    '/docs/training.html': [
        'sensevoice ms-swift', 'ms-swift sensevoice', 'sensevoice lora', 'sensevoicesmall lora',
        'sensevoice 微调', 'sensevoicesmall 微调', 'sensevoice fine-tuning',
    ],
    '/docs/home-assistant.html': ['home assistant', 'wyoming', 'home assistant assist'],
    '/docs/buzz.html': [
        'buzz', 'buzz subtitles', 'buzz 字幕', 'buzz word-level timings', 'buzz 词级时间戳',
        'buzz empty srt', 'buzz 空字幕', 'timestamp_granularities',
    ],
    '/docs/agent-integration.html': [
        'open webui', 'openwebui', 'chatbox', 'airi', 'pipecat', 'funasrsttservice',
        'langchain', 'langchain audio', 'audio search', '录音搜索', '录音检索',
        'livekit', 'livekit agents', 'jev livekit', 'livekit turn detection', 'livekit 接话',
        'whispering', 'linux dictation', 'linux 听写', 'videocaptioner',
    ],
    '/docs/installation.html': ['ascend', 'ascend npu', '昇腾', '昇腾 npu', 'torch_npu'],
    '/docs/native-transformers.html': [
        'fun-asr-nano', 'fun-asr-nano transformers',
        'nano ms-swift', 'fun-asr-nano ms-swift', 'ms-swift nano', 'ms-swift fun-asr-nano',
    ],
    '/blog/speech-30-days/': [
        '语音大模型入门', '30 天入门语音大模型', '语音识别入门', 'speech models', 'speech models in 30 days',
    ],
    '/blog/fun-asr-nano-guide.html': ['fun-asr'],
    '/blog/sensevoice-deployment-guide.html': [
        'sensevoice', 'sensevoicesmall', 'sensevoice license', 'sensevoice commercial use',
        'sensevoicesmall license', 'sensevoice 商用', 'sensevoicesmall 商用', 'sensevoice 许可',
    ],
    '/blog/sensevoice-emotion-language-detection.html': [
        'sensevoice emotion', 'sensevoice emotion recognition', 'sensevoice 情感', 'sensevoice 情绪',
        'sensevoice 情感识别', 'sensevoice 情绪识别', 'compare both on cpu',
    ],
    '/deploy/llama-cpp.html': [
        'sensevoice cpu', 'sensevoice gguf', 'windows subtitles', 'windows srt',
        'linux subtitles', 'macos subtitles', 'linux srt', 'mac srt', 'linux 字幕', 'mac 字幕',
        'windows 字幕', 'windows字幕', 'windows 离线字幕',
    ],
    '/deploy/qwen-audio-jev.html': ['qwen-audio-jev', 'jev', 'jev-tiny'],
    '/blog/generate-subtitles-srt-vtt-from-audio-video.html': [
        'sensevoice srt', 'sensevoice vtt', 'sensevoice subtitles', 'sensevoice 字幕',
        'nano srt', 'nano vtt', 'nano webvtt', 'nano subtitles', 'nano 字幕',
        'fun-asr-nano srt', 'fun-asr-nano vtt', 'fun-asr-nano webvtt',
        'fun-asr-nano subtitles', 'fun-asr-nano 字幕',
        'jev subtitles', 'jev 字幕',
    ],
    '/blog/jev-instrument-choice.html': [
        'jev instrument', 'jev choice', 'jev 乐器', 'jev 候选', '听音猜乐器',
    ],
    '/docs/qwen-audio-jev.html': [
        'jev batch', 'jev 批量推理', 'qwen-audio-jev batch', 'qwen-audio-jev 批量推理',
        'jev mapped_score', 'jev same_speaker', 'jev infer_batch',
        'rate my speech', 'speech quality', '语音质量评分', '录音打分',
    ],
    '/docs/qwen-audio-jev-finetuning.html': [
        'qwen-audio-jev finetune', 'qwen-audio-jev fine-tuning', 'qwen-audio-jev 微调',
        'ms-swift', 'jev ms-swift', 'qwen-audio-jev ms-swift', 'jev rlcd',
    ],
}


# Exact integration queries open the relevant recipe on longer pages.
# Use the rendered heading IDs for each language when they differ.
SEARCH_SECTIONS = {
    '/blog/sensevoice-deployment-guide.html': {
        'try-sensevoice': [
            'try sensevoice', 'sensevoice demo', 'sensevoice browser', 'sensevoice online',
            'online transcription', 'audio to text', '在线转写', '音频转文字', '语音转文字',
            'sensevoice 在线体验', 'sensevoice 在线转写', 'sensevoice 体验',
        ],
    },
    '/quickstart.html': {
        'learnharness': ['learnharness', 'learnharness dictation', 'learnharness 听写'],
    },
    '/models.html': {
        'fun-asr-mlt-nano': ['fun-asr-mlt-nano', 'fun-asr-mlt-nano-2512', 'mlt-nano', 'mlt nano'],
    },
    '/docs/qwen-audio-jev.html': {
        'jev-cpu': ['jev cpu', 'qwen-audio-jev cpu', 'jev-tiny cpu'],
    },
    '/deploy/llama-cpp.html': {
        'cpu-server': ['openwhispr', 'openwhispr self-hosted', 'openwhispr meetings', 'openwhispr 会议录音'],
    },
    '/deploy/realtime.html': {
        'microphone': [
            '麦克风', '麦克风实时转写', '麦克风实时识别', '浏览器实时转写',
            'microphone', 'live microphone', 'browser microphone', 'microphone transcription',
        ],
        'new-api': ['new api', 'new-api', 'new api realtime', 'new api 实时字幕'],
    },
    '/docs/command-line.html': {
        'yt-dlp': ['yt-dlp', 'yt-dlp subtitles', 'yt-dlp 字幕'],
    },
    '/docs/agent-integration.html': {
        'hermes-agent': ['hermes', 'hermes agent', 'hermes voice notes', 'hermes 语音消息'],
        'hermes-plugin': ['hermes plugin', 'hermes 插件', 'funasr-local', 'hermes funasr'],
        'hermes-cli': ['hermes cli'],
        'gguf-voice-notes': ['hermes gguf', 'hermes 粤语'],
        'autogpt': ['autogpt', 'auto gpt', 'autogpt voice', 'autogpt sensevoice', 'autogpt 语音输入', 'autogpt 听写'],
        'openclaw': ['openclaw', 'openclaw dictation', 'openclaw 听写', 'openclaw 实时听写'],
        'recorded-voice-notes': ['openclaw voice notes', 'openclaw 语音', 'openclaw 语音消息'],
    },
    '/docs/community.html': {
        'textgen': ['textgen', 'funasr_stt', 'textgen dictation', 'textgen 听写', 'textgen 语音输入'],
        'ragflow': ['ragflow', 'ragflow asr', 'ragflow m4a', 'ragflow audio', 'ragflow 录音', 'ragflow 语音转写'],
        'xinference': ['xinference', 'xinference srt', 'xinference nano', 'xinference 字幕'],
        'whisperlivekit': ['whisperlivekit', 'whisperlivekit sensevoice'],
        'openmaic': ['openmaic', 'openmaic.yml', 'openmaic asr', 'openmaic 语音识别'],
        'speechrecognition': ['speechrecognition'],
        'speech-to-speech': ['speech-to-speech', 'speech-to-speech sensevoice'],
        'markitdown': ['markitdown', 'markitdown audio'],
        'autoclip': ['autoclip'],
        'bili2text': ['bili2text'],
        'voxtype': ['voxtype'],
        'handy': ['handy'],
        'voiceink': ['voiceink', 'voiceink sensevoice', 'voiceink mac'],
        'capswriter-offline': ['capswriter', 'capswriter offline'],
    },
    '/docs/workflows.html': {
        'open-notebook': ['open notebook', 'open notebook stt', 'open notebook 转写', 'open notebook sensevoice'],
        'n8n-http-request-node': ['n8n', 'n8n form', 'n8n 转写'],
        'dify-speech-to-text': ['dify'],
        'n8n-jev': ['n8n jev', 'n8n turn detection', 'n8n 接话', 'jev n8n'],
        'anythingllm-and-screenpipe': [
            'anythingllm', 'anythingllm audio', 'anythingllm 音频导入',
            'screenpipe', 'screenpipe transcription', 'screenpipe 转写',
        ],
        'langflow': ['langflow', 'funasr transcription', 'langflow asr', 'langflow 语音转写'],
    },
}

ZH_SECTION_IDS = {
    'hermes-plugin': 'hermes-插件',
    'gguf-voice-notes': 'gguf-语音消息',
    'recorded-voice-notes': '语音消息',
    'n8n-http-request-node': 'n8n-http-request-节点',
    'dify-speech-to-text': 'dify-语音转文字',
    'anythingllm-and-screenpipe': 'anythingllm-和-screenpipe',
}


def write_search_indexes(stage: Path) -> None:
    indexes: dict[str, list] = {'zh': [], 'en': []}
    for path in sorted(stage.rglob('*.html')):
        if path.name == '404.html':
            continue
        soup = BeautifulSoup(path.read_text(), 'html.parser')
        heading = soup.select_one('h1')
        canonical = soup.select_one('link[rel="canonical"]')
        if heading is None or canonical is None:
            continue
        url = urlsplit(canonical['href']).path
        if url in {'/', '/en/'} or '/static/' in url or '/voice/' in url:
            continue
        # An alias may sort before its canonical page and contain outdated instructions.
        canonical_path = url + 'index.html' if url.endswith('/') else url
        if f'/{path.relative_to(stage).as_posix()}' != canonical_path:
            continue
        content = soup.select_one('.docs-article') or soup.select_one('main') or soup.select_one('article') or soup.body
        if content is None:
            continue
        for node in content.select('script, style, nav, .site-header, .site-footer'):
            node.decompose()
        entry = {
            'title': heading.get_text(' ', strip=True),
            'url': url,
            'text': content.get_text(' ', strip=True)[:24000],
        }
        route = url[3:] if url.startswith('/en/') else url
        if route in SEARCH_STARTS:
            entry['start_for'] = SEARCH_STARTS[route]
        if route in SEARCH_SECTIONS:
            sections = {}
            for anchor, queries in SEARCH_SECTIONS[route].items():
                if not url.startswith('/en/'):
                    anchor = ZH_SECTION_IDS.get(anchor, anchor)
                if content.find(id=anchor) is None:
                    raise ValueError(f'Missing search destination {url}#{anchor}')
                for query in queries:
                    sections[query] = anchor
            entry['sections'] = sections
            entry['start_for'] = [*entry.get('start_for', []), *sections]
        indexes['en' if url.startswith('/en/') else 'zh'].append(entry)
    for language, entries in indexes.items():
        (stage / f'search-{language}.json').write_text(json.dumps(entries, ensure_ascii=False))
