from pathlib import Path
import ast
import hashlib
import json
import re
import shlex
import sys
import xml.etree.ElementTree as ET
import zipfile
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup
import pytest

SITE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SITE_ROOT))
from build import _write_plugin_zip, build
from documentation import write_search_indexes


@pytest.fixture(scope='module')
def output(tmp_path_factory):
    path = tmp_path_factory.mktemp('documentation')
    build(path)
    return path


@pytest.mark.parametrize(('product', 'pages', 'fragment', 'server'), [
    ('en/', '', 'n8n-http-request-node', 'http-server'),
    ('', 'zh/', 'n8n-http-request-节点', 'http-服务'),
])
def test_n8n_form_and_sample_download_without_checkout(output, tmp_path, product, pages, fragment, server):
    from export_docs import export_documentation

    repo = SITE_ROOT.parents[1]
    filename = 'workflows.html'
    hub = BeautifulSoup((repo / 'gh-pages-output' / pages / 'index.html').read_text(), 'html.parser')
    assert hub.select_one(f'a[href="{filename}#{fragment}"]')
    export_documentation(output, tmp_path, aliases={'workflows': filename, 'agent-integration': 'agent.html'})

    for root, folder, setup in (
        (output, product + 'docs/', f'/{product}docs/agent-integration.html'),
        (tmp_path, pages, 'agent.html'),
    ):
        article = BeautifulSoup((root / folder / filename).read_text(), 'html.parser').select_one('.docs-article')
        section = article.find(id=fragment)
        turn = article.find('h2', id='n8n-jev')
        assert turn and article.select_one('a[href$="#n8n-jev"]')
        link = article.select_one('a[download="n8n-turn.json"]')
        assert link and link.find_previous('h2') == turn
        href = link['href']
        path = root / href.lstrip('/') if href.startswith('/') else root / folder / href
        assert path.resolve().is_relative_to(root.resolve() / 'assets')
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == '64555dbf44ddda35ee3f67f981c3990419deb32b5eb37b83b81c8a044113b2db'
        assert json.loads(data)['active'] is False
        assert article.select_one('a[href="https://github.com/QwenAudio/Qwen-Audio-Jev"]')
        steps = turn.find_next('ol').get_text(' ', strip=True)
        for term in ('Import from File', 'Execute workflow', 'Keep listening', 'Reply', '0.186', '0.998'):
            assert term in steps
        assert section
        assert section.find_next('ol').select_one(f'a[href="{setup}#{server}"]')
        for source in (repo / 'examples/openai_api/n8n-transcribe.json',
                       repo / 'examples/langflow/funasr-langflow.json',
                       SITE_ROOT / 'assets/audio/speech-sample.wav'):
            link = article.select_one(f'a[download="{source.name}"]')
            href = link['href']
            asset = root / href.lstrip('/') if href.startswith('/') else root / folder / href
            assert asset.resolve().is_relative_to(root.resolve() / 'assets')
            assert hashlib.sha256(source.read_bytes()).hexdigest()[:12] in asset.name
            assert asset.read_bytes() == source.read_bytes()


@pytest.mark.parametrize('name,folder,module', [
    ('funasr-speechrecognition', 'speech_recognition', 'funasr_recognizer.py'),
    ('markitdown-funasr', 'markitdown', 'markitdown_funasr.py'),
])
def test_plugin_zip_is_reproducible_and_matches_sources(output, tmp_path, name, folder, module):
    url = f'/assets/downloads/{name}.zip'
    package = output / url.lstrip('/')
    payload = package.read_bytes()
    assert _write_plugin_zip(tmp_path, name).read_bytes() == payload
    manifest = json.loads((output / 'deployment-manifest.json').read_text())
    assert manifest['assets'][url] == hashlib.sha256(payload).hexdigest()

    source = SITE_ROOT.parents[1] / 'examples' / folder
    with zipfile.ZipFile(package) as archive:
        names = ['pyproject.toml', module]
        assert archive.namelist() == [f'{name}/{item}' for item in names]
        for entry in archive.infolist():
            assert entry.external_attr >> 16 == 0o100644
            assert archive.read(entry) == (source / Path(entry.filename).name).read_bytes()


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_markitdown_plugin_commands_and_audio(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/community.html').read_text(), 'html.parser')
    heading = page.select_one('.docs-article h2#markitdown')
    lines = heading.find_next('pre').get_text().strip().splitlines()
    url = 'https://www.funasr.com/assets/downloads/markitdown-funasr.zip'
    assert [shlex.split(line) for line in lines] == [
        ['python', '-m', 'pip', 'install', url],
        ['markitdown', '--list-plugins'],
        ['markitdown', '--use-plugins', 'speech-sample.wav', '-o', 'notes.md'],
    ]
    sample = heading.find_next('a', download='speech-sample.wav')
    assert sample.find_previous('h2') == heading
    assert (output / sample['href'].lstrip('/')).is_file()


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_voxtype_sample_is_downloadable_next_to_the_command(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/community.html').read_text(), 'html.parser')
    heading = page.select_one('.docs-article h2#voxtype')
    sample = heading.find_next('a', download='speech-sample.wav')
    assert sample.find_previous('h2') == heading
    assert (output / sample['href'].lstrip('/')).read_bytes() == (
        SITE_ROOT / 'assets/audio/speech-sample.wav').read_bytes()
    assert f"transcribe --plain {sample['download']}" in heading.find_next('pre').get_text()


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_speechrecognition_local_audio_example(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/community.html').read_text(), 'html.parser')
    heading = page.select_one('.docs-article h2#speechrecognition')
    install, example = heading.find_all_next('pre', limit=2)
    url = 'https://www.funasr.com/assets/downloads/funasr-speechrecognition.zip'
    assert shlex.split(install.get_text()) == ['python', '-m', 'pip', 'install', url]
    sample = heading.find_next('a', download='speech-sample.wav')
    assert sample.find_previous('h2') == heading
    assert (output / sample['href'].lstrip('/')).read_bytes() == (
        SITE_ROOT / 'assets/audio/speech-sample.wav').read_bytes()
    code = example.get_text()
    ast.parse(code)
    assert 'load_recognizer_plugins()' in code and 'speech-sample.wav' in code
    assert 'recognize_funasr(' in code


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_speech_to_speech_ecosystem_entry_links_to_release_recipe(output, prefix):
    repo = 'https://github.com/huggingface/speech-to-speech'
    guide = f'/{prefix}docs/community.html#speech-to-speech'
    ecosystem = BeautifulSoup((output / prefix / 'ecosystem.html').read_text(), 'html.parser')
    cards = [card for card in ecosystem.select('.card')
             if card.select_one('.card-title a[href="' + repo + '"]')]
    assert len(cards) == 1
    links = {link['href'] for link in cards[0].select('a[href]')}
    assert {repo + '/pull/319', guide} <= links
    text = cards[0].get_text(' ', strip=True)
    assert 'SenseVoiceSmall' in text and 'PyPI' in text

    page = BeautifulSoup((output / prefix / 'docs/community.html').read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    assert article.select_one('#speech-to-speech')
    commands = '\n'.join(block.get_text() for block in article.select('pre code'))
    assert 'python transcribe.py speech-sample.wav --language zh' in commands
    assert 'python -m pip install "speech-to-speech[sensevoice]"' in commands
    assert 'speech-to-speech serve --stt sense-voice' in commands
    assert '--sense_voice_stt_device cpu' in commands and '--help' in commands
    text = article.get_text(' ', strip=True)
    assert 'LLM' in text and 'TTS' in text and '--log_transcripts' in text
    assert ('terminal' in text) if prefix else ('终端' in text)
    assert article.select_one('a[href$="/examples/speech_to_speech/transcribe.py"]')
    language = 'en' if prefix else 'zh'
    index = json.loads((output / f'search-{language}.json').read_text())
    assert any(row['url'] == f'/{prefix}docs/community.html' for row in index)


def test_bilingual_docs_have_navigation_and_real_source_content(output):
    for prefix in ('', 'en/'):
        index = BeautifulSoup((output / prefix / 'docs/index.html').read_text(), 'html.parser')
        assert index.select_one('[data-doc-search]')
        assert index.select_one('a[href$="/docs/moss-transcribe-diarize.html"]')
        moss = BeautifulSoup((output / prefix / 'docs/moss-transcribe-diarize.html').read_text(), 'html.parser')
        assert moss.select_one('.docs-sidebar')
        assert moss.select_one('.docs-toc a[href^="#"]')
        assert 'OpenMOSS' in moss.select_one('.docs-article').get_text()
        assert moss.select_one('.docs-article pre code')
        assert moss.select_one('[data-source-link]')['href'].endswith('.md')


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_jev_deployment_is_discoverable_and_keeps_decisions_separate_from_asr(output, prefix):
    root = output / prefix
    deploy = f'/{prefix}deploy/qwen-audio-jev.html'
    link = f'a[href="{deploy}"]'
    home = BeautifulSoup((root / 'index.html').read_text(), 'html.parser')
    assert home.select_one('[data-jev-guides] ' + link)
    selector = json.loads(home.select_one('#deployment-selector-data').string)
    assert 'qwen-audio-jev' not in {entry['id'] for entry in selector['entries']}

    for path in ('models.html', 'deploy/index.html', 'deploy/vllm.html', 'deploy/openai-api.html'):
        assert BeautifulSoup((root / path).read_text(), 'html.parser').select_one(link), path
    for slug in ('index', 'installation', 'model-selection', 'model-zoo', 'deployment-matrix',
                 'qwen-audio-jev', 'qwen-audio-jev-finetuning', 'python-api', 'runtime-guide',
                 'troubleshooting'):
        page = BeautifulSoup((root / 'docs' / f'{slug}.html').read_text(), 'html.parser')
        assert page.select_one('.docs-sidebar ' + link), slug
        assert page.select_one('.docs-body ' + link), slug

    language = 'en' if prefix else 'zh'
    index = json.loads((output / f'search-{language}.json').read_text())
    record, = [row for row in index if row['url'] == deploy]
    assert 'Qwen-Audio-Jev' in record['title']
    assert ('audio classification' if prefix else '音频分类') in record['text']


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_jev_cpu_example_validates_before_download_and_links_to_gpu_and_training(output, prefix):
    page = BeautifulSoup((output / prefix / 'deploy/qwen-audio-jev.html').read_text(), 'html.parser')
    commands = '\n'.join(node.get_text() for node in page.select('.command-block pre code'))
    assert re.search(r'qwen_audio_jev-[\w.-]+\.whl#sha256=[a-f0-9]{64}', commands)
    create, pytorch, sdk = [node.get_text() for node in page.select('.command-block pre code')[:3]]
    assert '-m venv' in create and 'torch torchaudio' in pytorch
    assert 'qwen-audio-jev[hf] @ ' in sdk and 'pip check' in sdk
    assert 'transformers' not in sdk and 'numpy' not in sdk
    match = re.search(r'/sdk-v([0-9.]+)/qwen_audio_jev-\1-py3-none-any\.whl#sha256=', sdk)
    assert match is not None
    version = match.group(1)
    release = f'https://github.com/QwenAudio/Qwen-Audio-Jev/releases/tag/sdk-v{version}'
    evidence = page.find('a', href=release)
    assert evidence and f'SDK {version}' in evidence.get_text()
    assert '==' not in commands and 'torchaudio' not in sdk
    assert 'examples/audios/choice.wav' in commands
    validate = commands.index('qwen-audio-jev --validate-only --input examples/choice.json')
    download = commands.index('hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny')
    assert validate < download < commands.index('qwen-audio-jev --gpus 0 --checkpoint')
    assert re.search(r'--revision [a-f0-9]{40}\b', commands)
    assert '/v1/audio/transcriptions' not in commands
    assert 'answers.instrument_family.choice' in page.get_text() and 'bass' in page.get_text()
    guide = f'/{prefix}docs/qwen-audio-jev.html'
    links = {a['href'] for a in page.select('main a[href]')}
    assert {guide, guide + '#jev-http', guide + '#jev-vllm', guide + '#jev-live',
            f'/{prefix}docs/qwen-audio-jev-finetuning.html'} <= links



@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_jev_automodel_links_reach_the_cpu_example(output, prefix):
    guide = f'/{prefix}docs/qwen-audio-jev.html'
    for source, section in (('deploy/qwen-audio-jev', '.detail-actions'), ('docs/python-api', '.docs-article')):
        page = BeautifulSoup((output / prefix / f'{source}.html').read_text(), 'html.parser')
        links = page.select(f'{section} a[href^="{guide}#"]')
        example, = [link for link in links if 'AutoModel' in link.get_text()]
        assert example['href'] == guide + '#jev-cpu'

    page = BeautifulSoup((output / guide[1:]).read_text(), 'html.parser')
    heading = page.find(id='jev-cpu').find_next('h2')
    assert 'CPU' in heading.get_text()
    sample = heading.find_next('a', download='choice.wav')
    assert sample['href'] == page.select_one('.docs-article audio')['src']
    assert sample.find_previous('h2') == heading
    code = sample.find_next('pre')
    assert code.find_previous('h2') == heading
    for term in ('AutoModel(', 'device="cpu"', 'choice.wav', 'instrument_family'):
        assert term in code.get_text()

@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_jev_quality_demo_and_private_cpu_path(output, prefix):
    path = 'qwen-audio-jev.html'
    demo = 'https://funaudiollm-qwen-audio-jev.hf.space/?demo=rate-my-speech'
    guide = f'/{prefix}docs/{path}'
    deploy = BeautifulSoup((output / prefix / 'deploy' / path).read_text(), 'html.parser')
    note = deploy.find('a', href=demo).parent
    assert note.find('a', href=guide + '#jev-cpu')
    assert '30' in note.get_text() and 'mapped score' in note.get_text()
    page = BeautifulSoup((output / guide[1:]).read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    assert article.find('a', href=demo) and article.find(id='jev-cpu')
    commands = '\n'.join(block.get_text() for block in article.select('pre code'))
    assert commands.index('mapped_score') < commands.index('git clone')


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_turn_detection_uses_local_paired_audio_and_links_to_workflows(output, prefix):
    route = f'/{prefix}docs/turn-detection.html'
    page = BeautifulSoup((output / route[1:]).read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    clips = article.select('.turn-clips audio[controls]')
    assert len(clips) == 2
    for clip, label, digest in zip(clips, 'ab', (
        '3fb4b9c1350d50e57b351fd820fedb9299f905165f0e5549aef440865a83627f',
        'c8bd3bac2e47b12994af10fbfda4155d05680aff974d14d7a746bc378c090256',
    )):
        assert clip['aria-label'].endswith(label.upper()) and clip['preload'] == 'none'
        assert 'autoplay' not in clip.attrs
        assert clip['src'] == f'/assets/audio/jev-turn-{label}.{digest[:12]}.wav'
        assert hashlib.sha256((output / clip['src'][1:]).read_bytes()).hexdigest() == digest
        assert clip.parent.select_one(f'a[download="jev-turn-{label}.wav"]')['href'] == clip['src']
    reveal = article.select_one('details:not([open])')
    assert reveal.summary and len(reveal.select('p strong')) == 2
    assert '0.186' in reveal.get_text() and '0.998' in reveal.get_text()
    for target in ('streaming-vad.html', 'agent-integration.html#livekit-agents', 'workflows.html#n8n-jev'):
        assert article.find('a', href=f'/{prefix}docs/{target}')
    for name in ('streaming-vad', 'qwen-audio-jev'):
        source = BeautifulSoup((output / prefix / 'docs' / f'{name}.html').read_text(), 'html.parser')
        assert source.select_one('.docs-article').find('a', href=route)
    language = 'en' if prefix else 'zh'
    rows = json.loads((output / f'search-{language}.json').read_text())
    for query in ('turn detection', 'end of turn', 'end-of-turn', 'turn completion', '话轮检测', '说完了吗', '语音接话'):
        assert [row['url'] for row in rows if query in row.get('start_for', [])] == [route]


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_jev_instrument_guide_serves_the_demo_recording_locally(output, prefix):
    guide = output / prefix / 'docs/qwen-audio-jev.html'
    article = BeautifulSoup(guide.read_text(), 'html.parser').select_one('.docs-article')
    player = article.select_one('audio[controls][src]')
    assert player and player['aria-label'] and 'autoplay' not in player.attrs
    assert player['preload'] == 'none'
    digest = '3663e6f8e84efd2f1d2feb0bc5d18cfa2646f0c0feaec2c00833a6eaf71df995'
    assert player['src'] == f'/assets/audio/jev-instrument.{digest[:12]}.wav'
    assert hashlib.sha256((output / player['src'][1:]).read_bytes()).hexdigest() == digest
    assert article.select_one('.audio-proof a[download="choice.wav"]')['href'] == player['src']
    assert article.select_one('a[href="https://magenta.tensorflow.org/datasets/nsynth"]')
    assert article.select_one('a[href="https://creativecommons.org/licenses/by/4.0/"]')
    assert article.select_one('a[href="https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/choice.json"]')


@pytest.mark.parametrize(('language', 'prefix', 'source_suffix'), [('zh', '', '_zh'), ('en', 'en/', '')])
def test_jev_vllm_guide_is_searchable_from_the_model_and_engine_guides(output, language, prefix, source_suffix):
    route = f'/{prefix}docs/qwen-audio-jev.html'
    jev = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    assert jev.select_one('[data-source-link]')['href'].endswith(f'/examples/qwen_audio_jev/README{source_suffix}.md')
    assert jev.select_one('.docs-article #jev-vllm')
    assert jev.select_one('.docs-article #jev-http')
    assert '/v1/systemone' in jev.select_one('.docs-article').get_text()
    demo = 'https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-instrument'
    link = jev.select_one(f'.docs-article a[href="{demo}"]')
    assert link and link.parent.find('a', href=demo.replace('tiny-instrument', 'rate-my-speech'))
    instructions = link.parent.find_next_sibling('p')
    assert 'Decide with Tiny' in instructions.get_text() and instructions.find('a', href='#jev-cpu')
    for preset in ('tiny-speakers', 'tiny-score'):
        url = f'https://funaudiollm-qwen-audio-jev.hf.space/?demo={preset}'
        assert jev.select_one(f'.docs-article a[href="{url}"]')
    for slug in ('model-selection', 'vllm'):
        page = BeautifulSoup((output / prefix / f'docs/{slug}.html').read_text(), 'html.parser')
        assert page.select_one(f'.docs-article a[href="{route}#jev-vllm"]')
        if slug == 'vllm':
            assert page.select_one(f'.docs-article a[href="{route}#jev-http"]')
    search = json.loads((output / f'search-{language}.json').read_text())
    assert any(row['url'] == route and 'vLLM' in row['title'] for row in search)


@pytest.mark.parametrize(('language', 'prefix'), [('zh', ''), ('en', 'en/')])
def test_jev_finetuning_is_reachable_from_training_and_search(output, language, prefix):
    route = f'/{prefix}docs/qwen-audio-jev-finetuning.html'
    training = BeautifulSoup((output / prefix / 'docs/training.html').read_text(), 'html.parser')
    assert training.select_one(f'.docs-article a[href="{route}"]')
    recipe = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    assert recipe.select_one('.docs-article a[href$="/finetune/esc10.ipynb"]')
    demo = 'https://funaudiollm-qwen-audio-jev.hf.space/?demo=esc10-waves'
    link = recipe.select_one(f'.docs-article a[href="{demo}"]')
    assert link and 'Classify sound' in link.parent.get_text()
    commands = '\n'.join(block.get_text() for block in recipe.select('.docs-article pre code'))
    pin = re.search(r'switch --detach ([0-9a-f]{40})', commands)
    assert pin and '--task speech_command --csv "$JEV_SOURCE/finetune/commands-$split.csv"' in commands
    for split in ('train', 'validation'):
        path = f'/blob/{pin.group(1)}/finetune/commands-{split}.csv'
        assert recipe.select_one(f'.docs-article a[href$="{path}"]')
    search = json.loads((output / f'search-{language}.json').read_text())
    assert any(row['url'] == route for row in search)
    assert training.select_one(f'.docs-article a[href="{route}#jev-ms-swift"]')
    assert recipe.select_one('.docs-article #jev-ms-swift')
    notebook = 'https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/quickstart.ipynb'
    assert recipe.select_one(f'.docs-article a[href="{notebook}"]')
    assert recipe.select_one('.docs-article a[href="https://huggingface.co/spaces/FunAudioLLM/Qwen-Audio-Jev?demo=portable-head"]')
    assert '--portable' in recipe.select_one('.docs-article').get_text()
    plugin = 'https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md'
    assert recipe.select_one(f'.docs-article a[href="{plugin}#install"]')
    commands = [pre.get_text().strip() for pre in recipe.select('.docs-article pre code')]
    launcher = 'python finetune/ms_swift/train_cpu.py --model ./jev-tiny --output ./jev-sft'
    assert commands.count(launcher) == 1
    assert recipe.select_one(f'.docs-article a[href="{plugin}#run-on-one-gpu"]')
    gpu = 'python finetune/ms_swift/train_cpu.py --device cuda --model ./jev-tiny --output ./jev-gpu'
    assert commands.count(gpu) == 1
    assert 'CUDA_VISIBLE_DEVICES=' not in commands
    assert recipe.select_one('a[href$="docs/environment.md#select-one-gpu"]')
    assert 'BF16' in recipe.select_one('.docs-article').get_text()
    assert 'jev-sft/checkpoint-2' in recipe.select_one('.docs-article').get_text()
    assert 'ms-swift' in next(row['start_for'] for row in search if row['url'] == route)


@pytest.mark.parametrize(('language', 'prefix', 'suffix'), [('zh', '', '_zh'), ('en', 'en/', '')])
def test_sensevoice_adapter_from_training_and_search(output, language, prefix, suffix):
    route = f'/{prefix}docs/training.html'
    page = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    assert article.select_one('a[href$="#sensevoice-ms-swift"]')
    assert article.select_one('#sensevoice-ms-swift')
    notebook = 'https://colab.research.google.com/github/QwenAudio/SenseVoice/blob/main/examples/ms_swift/quickstart.ipynb'
    repo = 'https://github.com/QwenAudio/SenseVoice'
    assert article.select_one(f'a[href="{notebook}"]')
    assert article.select_one(f'a[href="{repo}/blob/main/examples/ms_swift/README{suffix}.md"]')
    commands = [block.get_text().strip() for block in article.select('pre code')]
    expected = '\n'.join([
        'git clone --depth 1 https://github.com/QwenAudio/SenseVoice.git',
        'cd SenseVoice',
        'python -m pip install "torch<2.16" torchaudio --index-url https://download.pytorch.org/whl/cpu',
        'python -m pip install -r examples/ms_swift/requirements.txt',
        'hf download FunAudioLLM/SenseVoiceSmall --local-dir ./SenseVoiceSmall',
        'python examples/ms_swift/train.py --model ./SenseVoiceSmall --output ./sense-lora',
        'python examples/ms_swift/compare.py --model ./SenseVoiceSmall --adapter ./sense-lora',
    ])
    assert commands.count(expected) == 1
    assert '--train train.jsonl --validation val.jsonl --check-only' in article.get_text()
    search = json.loads((output / f'search-{language}.json').read_text())
    starts = next(row['start_for'] for row in search if row['url'] == route)
    assert {'sensevoice ms-swift', 'sensevoice lora', 'sensevoice 微调'} <= set(starts)


@pytest.mark.parametrize(('language', 'prefix', 'suffix'), [('zh', '', '_zh'), ('en', 'en/', '')])
def test_nano_ms_swift_is_reachable_from_training_and_search(output, language, prefix, suffix):
    route = f'/{prefix}docs/native-transformers.html'
    training = BeautifulSoup((output / prefix / 'docs/training.html').read_text(), 'html.parser')
    assert training.select_one(f'.docs-article a[href="{route}#nano-ms-swift"]')
    native = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    article = native.select_one('.docs-article')
    assert article.select_one('a[href$="#nano-ms-swift"]') and article.select_one('#nano-ms-swift')
    notebook = 'https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/ms_swift/quickstart.ipynb'
    for page in (native, training):
        assert page.select_one(f'.docs-article a[href="{notebook}"]')
    repo = 'https://github.com/QwenAudio/Fun-ASR'
    assert article.select_one(f'a[href="{repo}/tree/main/examples/ms_swift"]')
    assert article.select_one(f'a[href="{repo}/blob/main/examples/ms_swift/README{suffix}.md"]')
    commands = [block.get_text().strip() for block in article.select('pre code')]
    assert '\n'.join([f'git clone {repo}.git', 'cd Fun-ASR',
                      'python -m pip install -r examples/ms_swift/requirements.txt',
                      'python examples/ms_swift/train.py --output ./nano-lora']) in commands
    assert '--train train.jsonl --validation val.jsonl' in article.get_text()
    search = json.loads((output / f'search-{language}.json').read_text())
    starts = next(row['start_for'] for row in search if row['url'] == route)
    assert {'nano ms-swift', 'fun-asr-nano ms-swift', 'ms-swift nano'} <= set(starts)


@pytest.mark.parametrize('language,prefix,server', [('en', 'en/', 'http-server'), ('zh', '', 'http-服务')])
def test_langflow_starts_with_a_sample_and_a_local_endpoint(output, language, prefix, server):
    route = f'/{prefix}docs/workflows.html'
    article = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser').select_one('.docs-article')
    section = article.find('h2', id='langflow')
    steps = section.find_next('ol')
    assert steps.select_one(f'a[href="/{prefix}docs/agent-integration.html#{server}"]')
    assert steps.select_one('a[download="speech-sample.wav"]')
    launch = section.find_next('pre').get_text()
    assert 'python -m pip install langflow lfx-bundles' in launch
    assert 'LANGFLOW_SSRF_ALLOWED_HOSTS=127.0.0.1 langflow run --host 127.0.0.1' in launch
    assert 'LANGFLOW_SSRF_PROTECTION_ENABLED=false' not in article.get_text()
    assert 'FunASR Transcription' in article.get_text()
    link = article.select_one('a[download="funasr-langflow.json"]')
    assert link and link.find_previous('h2') == section
    assert link['href'].startswith('/assets/workflows/funasr-langflow.')
    for message in ('Unknown model', 'missing a text transcript'):
        assert message in article.get_text()
    assert article.select_one('a[href$="/examples/langflow/funasr-langflow.json"]')
    assert article.select_one('a[href$="/examples/langflow/LICENSE"]')
    graph = json.loads((output / link['href'].lstrip('/')).read_bytes())['data']
    assert graph['license'] == (SITE_ROOT.parents[1] / 'examples/langflow/LICENSE').read_text()
    assert len(graph['nodes']) == 3 and len(graph['edges']) == 2
    assert '{text}{error}' in article.get_text() and 'Chat Output' in article.get_text()
    search = json.loads((output / f'search-{language}.json').read_text())
    starts = next(row['start_for'] for row in search if row['url'] == route)
    assert {'langflow', 'funasr transcription', 'langflow 语音转写'} <= set(starts)
    assert {'n8n jev', 'n8n turn detection', 'n8n 接话'} <= set(starts)


@pytest.mark.parametrize('language,prefix,pages', [('en', 'en/', ''), ('zh', '', 'zh/')])
def test_open_notebook_downloads_and_model_selection(output, tmp_path, language, prefix, pages):
    from export_docs import export_documentation

    repo = SITE_ROOT.parents[1]
    route = f'/{prefix}docs/workflows.html'
    export_documentation(output, tmp_path, aliases={'workflows': 'workflows.html'})
    for root, page in ((output, route[1:]), (tmp_path, pages + 'workflows.html')):
        article = BeautifulSoup((root / page).read_text(), 'html.parser').select_one('.docs-article')
        heading = article.find('h2', id='open-notebook')
        assert heading and article.select_one('a[href$="#open-notebook"]')
        commands = heading.find_next('pre').get_text()
        assert 'docker compose -f docker-compose.yml -f funasr-stt.yaml up -d --build funasr-stt' in commands
        steps = heading.find_next('ol').get_text(' ', strip=True)
        for label in ('http://funasr-stt:8967/v1', 'http://127.0.0.1:8967/v1', 'STT',
                      'sensevoice', 'Speech-to-Text Model', '欢迎大家来体验达摩院推出的语音识别模型'):
            assert label in steps
        for source in (repo / 'examples/openai_api/funasr-stt.yaml', SITE_ROOT / 'assets/audio/speech-sample.wav'):
            link = next(a for a in article.select(f'a[download="{source.name}"]')
                        if a.find_previous('h2') == heading)
            href = link['href']
            asset = root / href[1:] if href.startswith('/') else (root / page).parent / href
            assert asset.resolve().is_relative_to(root.resolve() / 'assets')
            assert asset.read_bytes() == source.read_bytes()

    rows = json.loads((output / f'search-{language}.json').read_text())
    starts = next(row['start_for'] for row in rows if row['url'] == route)
    assert {'open notebook', 'open notebook stt', 'open notebook 转写'} <= set(starts)


@pytest.mark.parametrize('language,prefix,server', [('en', 'en/', 'http-server'), ('zh', '', 'http-服务')])
def test_vercel_ai_sdk_downloads_match_the_local_example(output, language, prefix, server):
    route = f'/{prefix}docs/javascript.html'
    page = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    section = article.find('h2', id='vercel-ai-sdk')
    assert section
    steps = section.find_next('ol')
    assert steps and steps.find_previous('h2') == section
    assert steps.select_one(f'a[href="/{prefix}docs/agent-integration.html#{server}"]')
    for folder, source in (
        ('examples', SITE_ROOT.parents[1] / 'examples/openai_api/funasr-transcription.mjs'),
        ('audio', SITE_ROOT / 'assets/audio/speech-sample.wav'),
    ):
        content = source.read_bytes()
        digest = hashlib.sha256(content).hexdigest()[:12]
        href = f'/assets/{folder}/{source.stem}.{digest}{source.suffix}'
        assert steps.select_one(f'a[download="{source.name}"][href="{href}"]')
        assert (output / href.lstrip('/')).read_bytes() == content
    assert 'funasrTranscription()' in article.get_text()
    assert 'npm install ai zod' in article.get_text()
    search = json.loads((output / f'search-{language}.json').read_text())
    starts = next(row['start_for'] for row in search if row['url'] == route)
    assert {'vercel ai sdk', 'ai sdk', 'ai sdk transcription', 'ai sdk 转写',
            'vercel ai sdk 转写', 'funasrtranscription'} <= set(starts)


def test_official_native_record_has_local_language_links_and_search(output):
    for language, prefix, suffix in (('zh', '', '_zh'), ('en', 'en/', '')):
        route = '/' + prefix + 'docs/official-native-vllm.html'
        page = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
        assert page.select_one('[data-source-link]')['href'].endswith(
            f'/docs/vllm_official_native_validation{suffix}.md')
        links = {link['href'] for link in page.select('.docs-article a[href]')}
        assert '/' + prefix + 'docs/native-vllm.html' in links
        assert '/' + prefix + 'docs/deployment-matrix.html' in links
        assert any('/docs/benchmark/vllm_official_native_20260907.json' in link for link in links)
        rows = json.loads((output / f'search-{language}.json').read_text())
        assert any(row['url'] == route and '2026-09-07' in row['title'] for row in rows)
        deploy = BeautifulSoup((output / prefix / 'deploy/vllm.html').read_text(), 'html.parser')
        commands = deploy.select_one('[data-section="commands"]').get_text()
        assert 'FunAudioLLM/Fun-ASR-Nano-2512-vllm' in commands
        assert 'allendou/' not in commands


@pytest.mark.parametrize('language, prefix, suffix, peer', [
    ('zh', '', '_zh', '/en/docs/gradio.html'),
    ('en', 'en/', '', '/docs/gradio.html'),
])
def test_gradio_uses_owned_sources_and_internal_discovery(output, language, prefix, suffix, peer):
    route = '/' + prefix + 'docs/gradio.html'
    path = output / route.lstrip('/')
    assert path.is_file(), route
    page = BeautifulSoup(path.read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    assert len(article.select('h2')) == 5
    assert page.select_one('[data-source-link]')['href'].endswith(f'/examples/openai_api/GRADIO{suffix}.md')
    assert page.select_one(f'a[href="{peer}"]')
    assert page.select_one(f'.docs-sidebar a[href="{route}"]')
    for slug in ('http-server', 'security', 'moss-transcribe-diarize', 'model-selection'):
        links = [a['href'] for a in article.select('a[href]')]
        assert any(urlsplit(link).path == '/' + prefix + f'docs/{slug}.html' for link in links)
    http = BeautifulSoup((output / prefix / 'docs/http-server.html').read_text(), 'html.parser')
    assert http.select_one(f'.docs-article a[href="{route}"]')
    index = BeautifulSoup((output / prefix / 'docs/index.html').read_text(), 'html.parser')
    assert index.select_one(f'a[href="{route}"]')
    search = json.loads((output / f'search-{language}.json').read_text())
    assert any(row['url'] == route and 'Gradio' in row['title'] for row in search)
    for marker in ('127.0.0.1', 'Python 3.12', 'gradio==6.26.0', 'moss-transcribe-diarize',
                   'sglang-omni', 'verbose_json', 'diarized_json', 'Authorization', 'allowlist'):
        assert marker in article.get_text(), (language, marker)


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_kubernetes_generated_commands_preserve_root_context_and_internal_security(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/kubernetes.html').read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    commands = '\n'.join(node.get_text() for node in article.select('pre code'))
    assert 'apply -k examples/openai_api/kubernetes' in commands
    assert 'apply -k .' not in commands
    assert '-f examples/openai_api/Dockerfile.moss' in commands
    assert '--model moss-transcribe-diarize --response-format verbose_json' in commands
    assert article.select_one(f'a[href="/{prefix}docs/security.html"]')


def test_deployment_limitations_use_short_heading_and_preserve_full_body(output):
    entries = json.loads((SITE_ROOT / 'data/deployments.json').read_text())['deployments']
    for language in ('zh', 'en'):
        for entry in entries:
            route = entry['routes'][language].lstrip('/')
            page = BeautifulSoup((output / route).read_text(), 'html.parser')
            callout = page.select_one('[data-section="limitations"] .limitation-callout')
            heading = callout.select_one('h2')
            expected = entry['translations'][language]['primary_limitation']
            assert heading.get_text() == ('已知限制' if language == 'zh' else 'Known limitations')
            assert heading.get_text() != expected
            summary = callout.select_one('p.limitation-summary')
            assert summary is not None, (language, entry['id'])
            assert summary.get_text() == expected, (language, entry['id'])
            assert not callout.select('.eyebrow')


@pytest.mark.parametrize(('language', 'prefix'), [('zh', ''), ('en', 'en/')])
def test_search_uses_canonical_content_even_when_an_alias_sorts_first(tmp_path, language, prefix):
    route = f'/{prefix}deploy/llama-cpp.html'
    for name, title in [('alias.html', 'Old'), ('deploy/llama-cpp.html', 'Current'), ('llama-cpp.html', 'Legacy')]:
        page = tmp_path / prefix / name
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(
            f'<link rel="canonical" href="https://www.funasr.com{route}">'
            f'<h1>{title}</h1><main><h3 id="cpu-server">{title} download</h3></main>'
        )

    write_search_indexes(tmp_path)
    rows = json.loads((tmp_path / f'search-{language}.json').read_text())
    assert rows == [{
        'url': route, 'title': 'Current', 'text': 'Current download',
        'start_for': [
            'sensevoice cpu', 'sensevoice gguf', 'windows subtitles', 'windows srt',
            'linux subtitles', 'macos subtitles', 'linux srt', 'mac srt', 'linux 字幕', 'mac 字幕',
            'windows 字幕', 'windows字幕', 'windows 离线字幕',
            'openwhispr', 'openwhispr self-hosted', 'openwhispr meetings', 'openwhispr 会议录音',
        ],
        'sections': {
            'openwhispr': 'cpu-server', 'openwhispr self-hosted': 'cpu-server',
            'openwhispr meetings': 'cpu-server', 'openwhispr 会议录音': 'cpu-server',
        },
    }]


def test_search_indexes_cover_each_non_homepage_sitemap_route_once(output):
    sitemap = ET.parse(output / 'sitemap.xml')
    routes = [urlsplit(loc.text).path for loc in sitemap.findall('.//{*}loc')]
    for language, prefix in [('zh', ''), ('en', 'en/')]:
        rows = json.loads((output / f'search-{language}.json').read_text())
        expected = [url for url in routes if url not in ('/', '/en/')
                    and url.startswith('/en/') == (language == 'en')]
        assert f'/{prefix}docs/' in expected
        assert sorted(row['url'] for row in rows) == sorted(expected)


def test_search_starting_pages_have_examples_in_both_languages(output):
    for language, prefix in [('en', '/en'), ('zh', '')]:
        rows = json.loads((output / f'search-{language}.json').read_text())
        starts = {}
        for row in rows:
            if 'start_for' not in row:
                continue
            path = output / row['url'].lstrip('/')
            if row['url'] == prefix + '/blog/speech-30-days/':
                # For the course index, follow the first lesson to its interactive example.
                page = BeautifulSoup((path / 'index.html').read_text(), 'html.parser')
                first = page.select_one('li[data-day="1"] a')
                assert first['href'] == row['url'] + 'day-01.html'
                lesson = BeautifulSoup((path / 'day-01.html').read_text(), 'html.parser')
                assert lesson.select_one('audio[controls][src]')
                assert lesson.select_one('a#run-model[href]')
            else:
                page = BeautifulSoup(path.read_text(), 'html.parser')
                assert page.select_one('pre'), row['url']
            for query in row['start_for']:
                assert query and query == query.strip().lower() and query not in starts
                starts[query] = row['url']
        assert starts['openclaw'] == starts['openclaw 语音'] == prefix + '/docs/agent-integration.html'
        assert starts['home assistant'] == starts['wyoming'] == prefix + '/docs/home-assistant.html'
        assert starts['buzz'] == starts['buzz 字幕'] == prefix + '/docs/buzz.html'
        assert starts['funasr'] == prefix + '/docs/quickstart.html'
        for client in ('open webui', 'openwebui', 'chatbox', 'airi', 'hermes agent', 'pipecat',
                       'langchain', 'langchain audio', 'audio search', '录音搜索', '录音检索',
                       'livekit', 'livekit agents', 'jev livekit', 'livekit turn detection', 'livekit 接话',
                       'funasrsttservice', 'whispering', 'linux dictation', 'linux 听写', 'videocaptioner'):
            assert starts[client] == prefix + '/docs/agent-integration.html'
        for term in ('ascend', 'ascend npu', '昇腾', '昇腾 npu', 'torch_npu'):
            assert starts[term] == prefix + '/docs/installation.html'
        assert 'npu' not in starts
        for query in ('compare both on cpu', 'sensevoice emotion', 'sensevoice 情感识别'):
            assert starts[query] == prefix + '/blog/sensevoice-emotion-language-detection.html'
        assert starts['fun-asr-nano'] == prefix + '/docs/native-transformers.html'
        subtitles = prefix + '/blog/generate-subtitles-srt-vtt-from-audio-video.html'
        for model in ('nano', 'fun-asr-nano'):
            for task in ('subtitles', '字幕', 'srt', 'vtt', 'webvtt'):
                assert starts[f'{model} {task}'] == subtitles
        assert 'nano' not in starts
        assert starts['qwen-audio-jev'] == prefix + '/deploy/qwen-audio-jev.html'
        assert starts['sensevoice'] == prefix + '/blog/sensevoice-deployment-guide.html'


def test_search_index_is_bilingual_and_links_to_emitted_pages(output):
    for language in ('zh', 'en'):
        rows = json.loads((output / f'search-{language}.json').read_text())
        assert len(rows) >= 12
        assert any('MOSS' in row['title'] for row in rows)
        for row in rows:
            path = row['url'].split('#')[0].lstrip('/')
            if path.endswith('/'):
                path += 'index.html'
            assert (output / path).is_file(), row['url']


def test_legacy_articles_and_new_pages_share_versioned_design(output):
    for relative in ('index.html', 'models.html', 'blog/index.html', 'donors.html', 'deploy/vllm.html'):
        soup = BeautifulSoup((output / relative).read_text(), 'html.parser')
        assert soup.select_one('link[href*="experience."][href$=".css"]'), relative
        assert soup.select_one('[data-primary-nav]'), relative
        links = soup.select('[data-primary-nav] a')
        assert links[-1]['href'].endswith('donors.html')
    home = (output / 'index.html').read_text()
    assert 'data-doc-search' in home
    assert 'Apache-2.0</dd>' not in home


def test_documentation_links_are_mapped_to_local_pages_or_repository(output):
    soup = BeautifulSoup((output / 'docs/model-selection.html').read_text(), 'html.parser')
    for link in soup.select('.docs-article a[href]'):
        href = link['href']
        assert href.startswith(('/', '#', 'https://', 'http://', 'mailto:')), href


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_model_selection_starts_with_one_cpu_model_and_bundled_audio(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/model-selection.html').read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    download = article.select_one('a[download="compare-asr.zip"]')
    assert download and download['href'] == '/assets/downloads/compare-asr.zip'
    with zipfile.ZipFile(output / download['href'].lstrip('/')) as archive:
        assert 'compare-asr/sample.wav' in archive.namelist()
        assert 'compare-asr/compare_asr.py' in archive.namelist()
    assert article.select_one(f'a[href="/{prefix}models.html#compare-asr"]')
    language = '' if prefix else '?lang=zh'
    assert article.select_one(f'a[href="https://www.funasr.com/tools/sensevoice/{language}"]')

    first, run = article.select('pre')[:2]
    assert download.find_next('pre') == first
    assert 'torch torchaudio' in first.get_text() and 'whl/cpu' in first.get_text()
    commands = [shlex.split(line) for line in run.get_text().strip().splitlines()]
    assert commands == [
        ['python', '-m', 'pip', 'install', 'funasr'],
        ['python', 'compare_asr.py', '--model', 'sensevoice'],
    ]


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_model_selection_renders_distinct_local_native_and_split_links(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/model-selection.html').read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    targets = {a['href'] for a in article.select('a[href]')}
    for slug in ('vllm', 'official-native-vllm', 'native-vllm', 'moss-transcribe-diarize'):
        assert f'/{prefix}docs/{slug}.html' in targets
    ids = [node['id'] for node in page.select('[id]')]
    assert ids.count('vllm-checkpoint-paths') == 1
    assert len(ids) == len(set(ids)), 'Existing and new section anchors must stay unique'


def test_source_fragment_links_keep_unicode_and_punctuation_boundaries(output):
    for prefix in ('', 'en/'):
        for path in (output / prefix / 'docs').glob('*.html'):
            soup = BeautifulSoup(path.read_text(), 'html.parser')
            ids = {node['id'] for node in soup.select('[id]')}
            for link in soup.select('.docs-article a[href^="#"]'):
                assert unquote(link['href'][1:]) in ids, (path, link['href'])


@pytest.mark.parametrize(('prefix', 'language'), [('', 'zh'), ('en/', 'en')])
def test_model_search_opens_the_matching_cpu_example(output, prefix, language):
    rows = json.loads((output / f'search-{language}.json').read_text())
    for path, section, queries in (
        ('models.html', 'fun-asr-mlt-nano', ('fun-asr-mlt-nano', 'mlt-nano')),
        ('docs/qwen-audio-jev.html', 'jev-cpu', ('jev cpu', 'qwen-audio-jev cpu')),
    ):
        for query in queries:
            entry, = [row for row in rows if query in row.get('start_for', ())]
            assert entry['url'] == f'/{prefix}{path}'
            assert entry['sections'][query] == section


@pytest.mark.parametrize(('prefix', 'label'), [('', 'CLI 参考'), ('en/', 'CLI reference')])
def test_quickstart_cli_link_stays_in_the_selected_language(output, prefix, label):
    page = BeautifulSoup((output / prefix / 'docs/quickstart.html').read_text(), 'html.parser')
    links = [a['href'] for a in page.select('.docs-article a[href]') if a.get_text(strip=True) == label]
    assert links == [f'/{prefix}docs/command-line.html']


def test_quickstart_examples_use_one_cpu_recording_in_both_languages(output):
    sample = next((output / 'assets/audio').glob('speech-sample.*.wav'))
    url = '/' + sample.relative_to(output).as_posix()
    examples = []
    for prefix in ('', 'en/'):
        page = BeautifulSoup((output / prefix / 'quickstart.html').read_text(), 'html.parser')
        for anchor in ('install', 'file-transcription', 'streaming', 'api-server', 'mcp', 'next'):
            assert page.find(id=anchor)
        assert page.select_one('audio')['src'] == url
        assert page.select_one('a[download="funasr-sample.wav"]')['href'] == url
        blocks = {
            node['id']: node.get_text().strip()
            for node in page.select('article pre[id]')
        }
        assert len(blocks) == len(page.select('article pre'))
        for text in blocks.values():
            assert '\xa0' not in text and not re.search(r'^\s*\$ ', text, re.MULTILINE)
        for name in ('file', 'batch', 'nano', 'stream', 'sdk'):
            ast.parse(blocks[name])
            assert 'funasr-sample.wav' in blocks[name]
        assert 'device="cpu"' in blocks['file'] and 'SenseVoiceSmall' in blocks['file']
        assert 'is_final=' in blocks['stream'] and 'cache=cache' in blocks['stream']
        assert blocks['sample'] == f'curl -fsSL https://www.funasr.com{url} -o funasr-sample.wav'
        serve = shlex.split(blocks['launch'])
        for flag, value in (('--device', 'cpu'), ('--model', 'sensevoice'),
                            ('--host', '127.0.0.1'), ('--port', '8000')):
            assert serve[serve.index(flag) + 1] == value
        base = 'http://127.0.0.1:8000'
        assert base + '/health' in blocks['health']
        assert base + '/v1/audio/transcriptions' in blocks['curl']
        assert 'file=@funasr-sample.wav' in blocks['curl'] and 'model=sensevoice' in blocks['curl']
        assert base + '/v1' in blocks['sdk'] and 'model="sensevoice"' in blocks['sdk']
        assert 'examples/mcp_server/funasr_mcp.py' in blocks['stdio']
        assert '--enable-mcp' not in page.get_text()
        examples.append(blocks)
    assert examples[0] == examples[1]


def test_section_based_quickstarts_are_searchable(output):
    for language, route in (('zh', '/quickstart.html'), ('en', '/en/quickstart.html')):
        rows = json.loads((output / f'search-{language}.json').read_text())
        assert any(row['url'] == route for row in rows)


@pytest.mark.parametrize(('product', 'pages', 'query'), [
    ('en/', '', ''),
    ('', 'zh/', '?lang=zh'),
])
def test_browser_transcription_from_home_demos_and_get_started(output, product, pages, query):
    url = 'https://funaudiollm-sensevoice-web.static.hf.space/' + query
    project = 'https://huggingface.co/spaces/FunAudioLLM/SenseVoice-Web' + query
    home = BeautifulSoup((output / product / 'index.html').read_text(), 'html.parser')
    models = BeautifulSoup((output / product / 'models.html').read_text(), 'html.parser')
    hub_path = SITE_ROOT.parents[1] / 'gh-pages-output' / pages / 'index.html'
    hub = BeautifulSoup(hub_path.read_text(), 'html.parser')
    local = 'https://www.funasr.com/tools/sensevoice/' + query
    assert home.select_one(f'.hero a[href="{local}"]')
    action = hub.select_one(f'.chapters section:first-child a[href="{url}"]')
    assert action and '256 MB' in action.get_text()
    assert hub.select_one(f'.reference a[href="{project}"]')
    assert models.select_one(f'#try-online a[href="{project}"]')
    note = models.select_one(f'#try-online p:has(a[href="{local}"])')
    assert note is not None
    assert ('stays on your device' if product else '不会上传') in note.get_text()
    for detail in ('SenseVoice', 'TXT', 'SRT', '256 MB', '32 MB', '5 minutes' if product else '5 分钟'):
        assert detail in note.get_text()


@pytest.mark.parametrize(('language', 'prefix', 'query'), [('en', 'en/', ''), ('zh', '', '?lang=zh')])
def test_sensevoice_offline_download_from_home_and_search(output, language, prefix, query):
    path = prefix + 'docs/sensevoice-offline.html'
    home = BeautifulSoup((output / prefix / 'index.html').read_text(), 'html.parser')
    link = home.select_one(f'.audio-proof a[href="/{path}"]')
    assert link and link.get_text(strip=True) == ('Download offline ZIP' if prefix else '离线版下载')
    index = json.loads((output / f'search-{language}.json').read_text())
    row = next(item for item in index if item['url'] == '/' + path)
    assert {'sensevoice offline', 'offline transcription', '离线版下载', '离线转写'} <= set(row['start_for'])

    page = BeautifulSoup((output / path).read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    links = [a['href'] for a in article.select('a[href]')]
    archive = 'https://www.funasr.com/downloads/sensevoice/1a8d6c268544/SenseVoice-Offline.zip'
    assert links[:2] == [archive, archive + '.sha256']
    demo = archive.rsplit('/', 1)[0] + '/transcribe-and-save'
    assert links[2] == demo + '.mp4'
    player, = article.select('video')
    assert article.select_one('#offline-download').find_next('a')['href'] == archive
    assert player['id'] == 'offline-demo' and player['aria-label']
    assert ('Resume' if prefix else '继续') in article.get_text()
    assert player['src'] == demo + '.mp4' and player['poster'] == demo + '.png'
    assert player['preload'] == 'none' and not player.has_attr('autoplay')
    assert all(player.has_attr(attr) for attr in ('controls', 'muted', 'playsinline'))
    assert not player.find_previous('h2')
    assert '24' in article.get_text() and '6.44' in article.get_text()
    web = 'https://funaudiollm-sensevoice-web.static.hf.space/?demo='
    suffix = '' if prefix else '&lang=zh'
    assert links[3:6] == [web + 'video' + suffix, web + 'edit' + suffix,
                          'https://github.com/QwenAudio/SenseVoice/tree/main/web/portable']
    assert 'https://funaudiollm-sensevoice-web.static.hf.space/' + query in links
    assert f'/{prefix}deploy/llama-cpp.html#windows-subtitles' in links
    assert 'https://github.com/QwenAudio/SenseVoice/tree/main/web/portable' in links
    assert article.select_one('pre').get_text(strip=True) == '我想问我在滨海新区有房。'
    for detail in ('SenseVoice-Offline/index.html', '0.25', '5 minutes' if prefix else '5 分钟',
                   '32 MB', 'Save SRT' if prefix else '下载 SRT', 'Open subtitles' if prefix else '打开字幕'):
        assert detail in article.get_text()


def test_only_exact_sensevoice_download_urls_are_served_separately():
    from validate import _local_route

    page = '/docs/sensevoice-offline.html'
    archive = 'https://www.funasr.com/downloads/sensevoice/1a8d6c268544/SenseVoice-Offline.zip'
    demo = archive.rsplit('/', 1)[0] + '/transcribe-and-save'
    for url in (archive, archive + '.sha256', demo + '.mp4', demo + '.png'):
        assert _local_route(url, page) is None
        for variant in (url + '.bak', url + '?download=true', url.replace('1a8d6c268544', 'latest'),
                        url.replace('https:', 'http:'), urlsplit(url).path):
            assert _local_route(variant, page) is not None


def test_video_poster_is_checked_even_when_video_source_is_valid(tmp_path):
    from validate import _validate_page

    page = tmp_path / 'index.html'
    page.write_text('<head><link rel="icon" href="/favicon.png" type="image/png"></head>'
                    '<video src="/demo.mp4" poster="/missing.png"></video>')
    for name in ('favicon.png', 'demo.mp4'):
        (tmp_path / name).touch()
    assert _validate_page(tmp_path, page, '/favicon.png') == ['/index.html: broken internal link /missing.png']


def test_github_pages_hubs_have_task_navigation_and_search_handoff():
    root = SITE_ROOT.parents[1]
    for relative, destination in (('index.html', '/en/docs/'), ('zh/index.html', '/docs/')):
        soup = BeautifulSoup((root / 'gh-pages-output' / relative).read_text(), 'html.parser')
        assert len(soup.select('.chapters section')) == 4
        for href in ('agent.html#openclaw', 'buzz.html', 'home-assistant.html'):
            assert soup.select_one(f'main nav a[href="{href}"]')
        assert soup.select_one('.reference a[href="agent.html"]')
        assert soup.select_one('form[role="search"]')['action'] == 'https://www.funasr.com' + destination
        assert soup.select_one('a[href$="moss-transcribe-diarize.html"]')
        assert soup.select_one('a[href$="api.html"]')
        assert '170x' not in soup.get_text()


@pytest.mark.parametrize('language, prefix, suffix, peer', [
    ('zh', '', '_zh', '/en/docs/agent-integration.html'),
    ('en', 'en/', '', '/docs/agent-integration.html'),
])
def test_agent_guide_has_shared_sources_discovery_and_twelve_sections(output, language, prefix, suffix, peer):
    route = '/' + prefix + 'docs/agent-integration.html'
    path = output / route.lstrip('/')
    assert path.is_file(), route
    page = BeautifulSoup(path.read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    assert len(article.select('h2')) == 12
    assert article.select_one('h2#autogpt').get_text(strip=True) == 'AutoGPT'
    assert article.select_one('h2#openclaw').get_text(strip=True) == 'OpenClaw'
    assert 'openclaw config validate' in article.get_text(' ', strip=True)
    assert article.select_one('a[href="#pipecat"]')
    assert article.select_one('h2#pipecat').get_text(strip=True) == 'Pipecat'
    ecosystem = BeautifulSoup((output / prefix / 'ecosystem.html').read_text(), 'html.parser')
    assert ecosystem.select_one(f'a[href="{route}#pipecat"]')
    assert article.select_one('a[href="#langchain"]')
    search = article.select_one('h2#langchain')
    assert search.get_text(strip=True) == 'LangChain'
    assert 'search_audio.py --query gold' in search.find_next_sibling('pre').get_text()
    assert ecosystem.select_one(f'a[href="{route}#langchain"]')
    assert article.select_one('a[href="#livekit-agents"]')
    livekit = article.select_one('h2#livekit-agents')
    assert livekit.get_text(strip=True) == 'LiveKit Agents'
    assert 'livekit_turn.py --checkpoint checkpoints/jev-tiny' in livekit.find_next_sibling('pre').get_text()
    assert article.select_one('a[href="https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/tasks/turn_completion/README.md#livekit-agents"]')
    assert ecosystem.select_one(f'a[href="{route}#livekit-agents"]')
    voice = article.find('h3', string=lambda value: value and 'Chatbox' in value)
    assert voice is not None
    setup = voice.find_next_sibling('ol')
    assert setup is not None
    for field in ('http://127.0.0.1:8000/v1', 'sensevoice', 'Speech recognition',
                  'Correct recognition errors with AI'):
        assert field in setup.get_text(' ', strip=True), (language, field)
    server = 'http-server' if language == 'en' else 'http-服务'
    assert article.select_one('a[href="#whispering"]')
    whispering = article.select_one('h3#whispering')
    intro = whispering.find_next_sibling('p')
    assert intro.select_one(f'a[href="#{server}"]')
    assert intro.select_one('a[href="https://github.com/EpicenterHQ/epicenter/releases/tag/v7.11.0"]')
    settings = whispering.find_next_sibling('ol')
    for field in ('Transcription Service', 'Speaches', 'Base URL', 'Model ID', 'Output Language', 'Auto'):
        assert field in settings.get_text(' ', strip=True), (language, field)
    # The 7.11.0 client appends the entire /v1/audio/transcriptions path.
    assert [code.get_text() for code in settings.select('code')] == ['http://127.0.0.1:8000', 'sensevoice']
    airi = article.find('h3', string=lambda value: value and 'AIRI' in value)
    assert airi is not None
    command = shlex.split(airi.find_next_sibling('pre').get_text().replace('\\\n', ' '))
    assert command[0] == 'funasr-server'
    assert command[command.index('--host') + 1] == '127.0.0.1'
    assert command[command.index('--cors-origin') + 1] == 'http://localhost:5173'
    settings = airi.find_next_sibling('ol').get_text(' ', strip=True)
    for field in ('OpenAI Compatible', 'http://127.0.0.1:8000/v1/', 'local-development',
                  'sensevoice', 'Speech recognition'):
        assert field in settings, (language, field)
    assert ('Confidence Threshold' if language == 'en' else '置信度阈值') in article.get_text()
    screenpipe = article.select_one('h3#screenpipe').find_next_sibling('ol')
    assert [code.get_text() for code in screenpipe.select('code')][:3] == [
        'http://127.0.0.1:8000', '/v1', 'sensevoice',
    ]
    for label in ('Test and enable', 'MP3', 'Timeline', 'Audio'):
        assert label in screenpipe.get_text()
    assert article.select_one('a[href="#videocaptioner"]')
    captioner = article.select_one('h3#videocaptioner')
    assert captioner.find_next_sibling('p').select_one(f'a[href="#{server}"]')
    community = BeautifulSoup((output / prefix / 'docs/community.html').read_text(), 'html.parser')
    assert community.select_one(f'a[href="{route}#videocaptioner"]')
    hermes = article.find('h3', string=lambda value: value and 'Hermes Agent' in value)
    assert hermes is not None
    clip_config = hermes.find_next_sibling('pre').get_text().splitlines()
    assert '  provider: openai' in clip_config
    assert '  streaming: false' in clip_config
    assert '    base_url: http://127.0.0.1:8000/v1' in clip_config
    assert '    api_key: ""' in clip_config
    assert '    model: sensevoice' in clip_config
    assert '  streaming_stt: "off"' in clip_config
    assert page.select_one('[data-source-link]')['href'].endswith(f'/docs/agent_integration{suffix}.md')
    links = {a['href'] for a in article.select('a[href]')}
    assert peer in links
    routes = {urlsplit(link)._replace(fragment='').geturl() for link in links}
    for slug in ('http-server', 'workflows', 'javascript', 'speaker-emotion', 'model-selection', 'security'):
        assert '/' + prefix + 'docs/' + slug + '.html' in routes
    index = BeautifulSoup((output / prefix / 'docs/index.html').read_text(), 'html.parser')
    assert index.select_one(f'a[href="{route}"]')
    search = json.loads((output / f'search-{language}.json').read_text())
    assert any(row['url'] == route and 'Agent' in row['title'] for row in search)
    text = article.get_text(' ', strip=True)
    for marker in ('127.0.0.1', '/v1/audio/transcriptions', '/v1/models', '/health',
                   'verbose_json', 'transcribe_audio', 'FUNASR_DEVICE',
                   'FUNASR_MODEL', 'sentence_info', '--lang', '--segment-mode', '60000'):
        assert marker in text, (language, marker)
    assert '31-language LLM-based ASR with timestamps' not in text
    assert '31 语种 LLM-based ASR，支持时间戳' not in text


def test_agent_http_quickstart_uses_one_sample_in_all_four_languages():
    docs = SITE_ROOT.parents[1] / 'docs'
    recipes = []
    for suffix in ('', '_zh', '_ja', '_ko'):
        source = (docs / f'agent_integration{suffix}.md').read_text()
        http, scripts = source.split('## MCP ', 1)
        assert 'git clone' not in http
        assert 'git checkout --detach' not in source
        assert 'git clone --depth 1' in scripts
        blocks = re.findall(r'^```(?:bash|python)\n(.*?)^```', http, re.M | re.S)
        recipes.append(blocks)
        assert 'python -m pip install funasr fastapi uvicorn python-multipart' in blocks[0]
        launches = [block for block in blocks if 'funasr-server ' in block]
        assert len(launches) == 2
        for device, block in zip(('cpu', 'cuda'), launches):
            assert block.count('funasr-server ') == 1
            assert f'--device {device}' in block and '--model sensevoice' in block
        request, = [block for block in blocks if '/v1/audio/transcriptions' in block]
        assert 'asr_example_zh.wav -o sample.wav &&' in request
        assert 'file=@sample.wav' in request and 'model=sensevoice' in request
        assert 'with open("sample.wav", "rb")' in blocks[-1]
    assert all(blocks == recipes[0] for blocks in recipes[1:])


def test_livekit_replay_runs_from_the_jev_checkout_in_four_languages():
    docs = SITE_ROOT.parents[1] / 'docs'
    for suffix in ('', '_zh', '_ja', '_ko'):
        path = docs / f'agent_integration{suffix}.md'
        section = path.read_text().split('## LiveKit Agents\n', 1)[1].split('\n## ', 1)[0]
        assert 'https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/tasks/turn_completion/README.md#livekit-agents' in section
        assert '0.124' in section and '0.998' in section
        block, = re.findall(r'^```bash\n(.*?)^```', section, re.M | re.S)
        assert block.splitlines() == [
            "python -m pip install '.[hf]' livekit-agents livekit-plugins-silero",
            "python examples/tasks/turn_completion/livekit_turn.py --checkpoint checkpoints/jev-tiny",
        ]


def test_pipecat_examples_match_in_all_four_languages():
    docs = SITE_ROOT.parents[1] / 'docs'
    recipes = []
    for suffix in ('', '_zh', '_ja', '_ko'):
        path = docs / f'agent_integration{suffix}.md'
        section = path.read_text().split('## Pipecat\n', 1)[1].split('\n## ', 1)[0]
        install, example, replay = re.findall(r'^```\w+\n(.*?)^```', section, re.M | re.S)
        assert '"pipecat-ai[funasr]"' in install
        assert 'create_file_resampler().resample(audio.tobytes(), rate, 16000)' in example
        assert 'stt.run_stt(pcm)' in example
        compile(example, str(path), 'exec')
        assert 'python pipecat_turn.py speech-sample.wav --checkpoint ./jev-tiny' in replay
        recipes.append((install, example, replay))
    assert all(recipe == recipes[0] for recipe in recipes[1:])


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_pipecat_replay_and_bili2text_setup(output, prefix):
    repo = SITE_ROOT.parents[1]
    pages = output / prefix / 'docs'
    guide = BeautifulSoup((pages / 'agent-integration.html').read_text(), 'html.parser')
    for source in (repo / 'examples/qwen_audio_jev/pipecat_turn.py',
                   SITE_ROOT / 'assets/audio/speech-sample.wav'):
        link = next(a for a in guide.select(f'a[download="{source.name}"]')
                    if a.find_previous('h2').get('id') == 'pipecat')
        asset = output / link['href'].lstrip('/')
        assert asset.resolve().is_relative_to(output.resolve() / 'assets')
        assert hashlib.sha256(source.read_bytes()).hexdigest()[:12] in asset.name
        assert asset.read_bytes() == source.read_bytes()

    community = BeautifulSoup((pages / 'community.html').read_text(), 'html.parser')
    command = community.select_one('h2#bili2text').find_next('pre').get_text()
    assert 'bili2text tx sample.mp4 --provider sensevoice --model ./sensevoice' in command
    assert 'chn_jpn_yue_eng_ko_spectok.bpe.model' in command


def test_agent_recipes_are_bilingual_and_use_existing_script_options():
    root = SITE_ROOT.parents[1]
    recipes = []
    for suffix in ('', '_zh'):
        path = root / f'docs/agent_integration{suffix}.md'
        assert path.is_file(), path
        source = path.read_text()
        blocks = re.findall(r'^```(\w+)\n(.*?)^```', source, re.M | re.S)
        commands = []
        structured = []
        for language, code in blocks:
            if language == 'python':
                tree = ast.parse(code)
                compile(tree, str(path), 'exec')
                assert any(isinstance(node, ast.With) for node in ast.walk(tree))
                structured.append((language, ast.dump(tree)))
            elif language == 'json':
                data = json.loads(code)
                structured.append((language, data))
                if 'talk' in data:
                    assert data['talk']['transcription'] == {'provider': 'funasr'}
                    assert data['env']['vars']['FUNASR_WS_URL'] == 'ws://127.0.0.1:10095'
                    continue
                if 'tools' in data:
                    entry, = data['tools']['media']['models']
                    assert entry['command'] == 'funasr' and entry['capabilities'] == ['audio']
                    continue
                if data.get('command') == 'curl':
                    assert 'response_format=text' in data['args']
                    continue
                config = data['mcpServers']['funasr']
                assert config['command'].endswith('/bin/python')
                assert config['args'][0].endswith('/examples/mcp_server/funasr_mcp.py')
                assert config['env']['FUNASR_DEVICE'] == 'cpu'
            elif language == 'bash':
                commands.extend(tokens for line in code.replace('\\\n', ' ').splitlines()
                                if (tokens := shlex.split(line, comments=True)))
        assert any(kind == 'json' and 'mcpServers' in data for kind, data in structured)
        recipes.append({'shell': commands, 'structured': structured})
        transcribe, embed = [cmd for cmd in commands if cmd[0] == 'videocaptioner']
        assert transcribe[1:3] == ['transcribe', 'clip.mp4']
        for flag, value in [('--asr', 'whisper-api'), ('--whisper-api-base', 'http://127.0.0.1:8000/v1'),
                            ('--whisper-api-key', 'local'), ('--whisper-model', 'sensevoice')]:
            assert transcribe[transcribe.index(flag) + 1] == value
        assert '--word-timestamps' not in transcribe
        assert transcribe[transcribe.index('-o') + 1] == 'clip.local.srt'
        assert embed[1:] == ['synthesize', 'clip.mp4', '-s', 'clip.local.srt',
                             '--subtitle-mode', 'soft', '-o', 'clip.subtitled.mp4']
        scripts = []
        for command in commands:
            if command[0] == 'funasr-server':
                assert command[command.index('--host') + 1] == '127.0.0.1'
                assert command[command.index('--model') + 1] == 'sensevoice'
                script = root / 'funasr/bin/server.py'
            elif command[:2] == ['python', 'examples/tasks/turn_completion/livekit_turn.py']:
                # This command runs in the separate Jev checkout, tested above.
                continue
            elif command[0] == 'python' and command[1].startswith('examples/'):
                script = root / command[1]
                scripts.append(command[1])
            else:
                continue
            assert script.is_file(), script
            tree = ast.parse(script.read_text())
            options = {arg.value for node in ast.walk(tree)
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                       and node.func.attr == 'add_argument' for arg in node.args
                       if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
            for token in command[1:]:
                if token.startswith('--'):
                    assert token in options, (script, token)
            if script.name == 'funasr_input.py':
                assert '--lang' not in command
        assert set(scripts) == {'examples/langchain/search_audio.py',
                                'examples/mcp_server/funasr_mcp.py',
                                'examples/voice_input/funasr_input.py',
                                'examples/subtitle/generate_subtitle.py'}
    assert recipes[0] == recipes[1]


@pytest.mark.parametrize('language,prefix,suffix', [('en', 'en/', ''), ('zh', '', '_zh')])
def test_historical_benchmark_preserves_frozen_tables_and_discovery(output, language, prefix, suffix):
    frozen = json.loads((SITE_ROOT / 'tests/fixtures/historical_asr_tables.json').read_text())
    record = next(item for item in frozen['pages'] if item['language'] == language)
    route = '/' + prefix + 'docs/historical-asr-benchmark.html'
    path = output / route.lstrip('/')
    assert path.is_file(), route
    page = BeautifulSoup(path.read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    tables = article.select('table')
    assert len(tables) == 3
    assert len(article.select('h2')) == 4
    for table, expected in zip(tables, record['tables']):
        actual = [[' '.join(cell.get_text().split()) for cell in row.select('th,td')]
                  for row in table.select('tr')]
        assert actual == [[cell['text'] for cell in row] for row in expected['rows']]
    assert page.select_one('[data-source-link]')['href'].endswith(
        f'/docs/benchmark/historical_asr{suffix}.md')
    links = {link['href'] for link in article.select('a[href]')}
    for slug in ('agent-integration', 'vllm', 'model-selection', 'benchmark-method', 'realtime-benchmark'):
        assert '/' + prefix + 'docs/' + slug + '.html' in links
    assert ('/docs/' if prefix else '/en/docs/') + 'historical-asr-benchmark.html' in links
    assert 'https://github.com/QwenAudio/Fun-ASR/issues/106' in links
    assert 'https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512' in links
    original_path = urlsplit(record['requested_url']).path.removeprefix('/FunASR/')
    assert f"https://github.com/modelscope/FunASR/blob/{frozen['source_commit']}/{original_path}" in links
    index = BeautifulSoup((output / prefix / 'docs/index.html').read_text(), 'html.parser')
    assert index.select_one(f'a[href="{route}"]')
    search = json.loads((output / f'search-{language}.json').read_text())
    assert any(row['url'] == route for row in search)


@pytest.mark.parametrize('suffix', ['', '_zh'])
def test_historical_benchmark_does_not_advertise_missing_scripts_as_runnable(suffix):
    root = SITE_ROOT.parents[1]
    source_path = root / f'docs/benchmark/historical_asr{suffix}.md'
    assert source_path.is_file()
    source = source_path.read_text()
    blocks = re.findall(r'^```(\w+)\n(.*?)^```', source, re.M | re.S)
    assert len(blocks) == 2 and all(language == 'text' for language, _ in blocks)
    commands = [line for _, block in blocks for line in block.splitlines() if line.startswith('python ')]
    assert commands == ['python benchmark/run_full_benchmark.py',
                        'python benchmark/run_remaining.py',
                        'python benchmark/fix_sensevoice_cer.py']
    for command in commands:
        assert not (root / command.split()[1]).exists()
    for marker in ('11,539', '11,541', '169.6x', '211.8x', 'RTFx', '2026-09-07'):
        assert marker in source
    for marker in (('来源不完整', '不是测量日期', '不能直接执行', '不计算 CER/WER') if suffix
                   else ('incomplete provenance', 'not the measurement date', 'cannot be run directly', 'does not compute CER/WER')):
        assert marker in source
    if not suffix:
        assert 'Reproduce the 184-file long-audio benchmark' not in (root / 'docs/use_case_showcase.md').read_text()


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_sensevoice_keyword_examples(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/keyword-spotting.html').read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    demo = 'examples/training_free_kws/demo.py'
    commands = [shlex.split(line) for block in article.select('pre')
                for line in block.get_text().replace('\\\n', ' ').splitlines() if demo in line]
    assert ['python', demo, '--synthetic'] in commands
    assert ['python', demo, '--heldout-demo', '--export_hits_dir', './kws_hits'] in commands
    custom, = [cmd for cmd in commands if '--enroll_wav' in cmd]
    for flag, value in (('--enroll_wav', 'phrase.wav'), ('--query_wav', 'recording.wav'),
                        ('--subspace_npz', 'examples/training_free_kws/assets/cal_subspace_layer30.npz')):
        assert custom[custom.index(flag) + 1] == value
    assert article.select_one('a[href$="/assets/ATTRIBUTION.md"]')
    assert article.select_one('a[href$="/assets/detected_old_woman_spk5911_0.72s_1.26s.wav"]')
    assert '0.8662' in article.get_text()


@pytest.mark.parametrize(('language', 'prefix'), [('zh', ''), ('en', 'en/')])
def test_jev_mixed_batch_links_the_fixture_to_the_cpu_example(output, language, prefix):
    route = f'/{prefix}docs/qwen-audio-jev.html'
    page = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    fixture = article.select_one('a[href$="/examples/batch.jsonl"]')
    commands = [block.get_text() for block in article.select('pre')]
    repo = 'https://github.com/QwenAudio/Qwen-Audio-Jev'
    setup, = [s for s in commands if 'export FUNASR_SOURCE=' in s]
    assert f'git clone {repo}.git\n' in setup and 'switch --detach' not in setup
    assert fixture and fixture['href'] == f'{repo}/blob/main/examples/batch.jsonl'
    example, = [s for s in commands if 'batch_size=3' in s]
    assert all(field in example for field in ('jev_base_dir', 'instrument_family', 'same_speaker', 'mapped_score'))
    search = json.loads((output / f'search-{language}.json').read_text())
    entry, = [row for row in search if row['url'] == route]
    assert 'mapped_score' in entry['text']
    assert {'jev batch', 'jev 批量推理', 'jev mapped_score', 'jev same_speaker'} <= set(entry['start_for'])


@pytest.mark.parametrize(('language', 'prefix'), [('zh', ''), ('en', 'en/')])
def test_interview_subtitles_and_speaker_label_search(output, language, prefix):
    route = f'/{prefix}docs/command-line.html'
    page = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    assert article.select_one('#speakers-and-hotwords')
    assert article.select_one('a[href="#speakers-and-hotwords"]')
    commands = [block.get_text() for block in article.select('pre')]
    example, = [s for s in commands if '--speakers 2' in s]
    assert 'funasr interview.wav --device cpu --speakers 2 -f srt -o ./subs' in example
    assert '--speakers auto' in example
    assert '[Speaker 0]' in article.get_text() and 'segments[].speaker' in article.get_text()
    search = json.loads((output / f'search-{language}.json').read_text())
    entry, = [row for row in search if row['url'] == route]
    assert {'speaker subtitles', 'interview subtitles', '说话人字幕', '双人访谈'} <= set(entry['start_for'])


@pytest.mark.parametrize(('language', 'prefix'), [('zh', ''), ('en', 'en/')])
def test_buzz_word_export_and_search(output, language, prefix):
    route = f'/{prefix}docs/buzz.html'
    page = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    assert article.select_one('#buzz-word-timings')
    assert 'segments[].words' in article.get_text() and 'HTTP 422' in article.get_text()
    commands = [block.get_text() for block in article.select('pre')]
    curl, = [s for s in commands if 'curl ' in s]
    fields = shlex.split(curl.replace('\\\n', ' '))
    assert {'model=sensevoice', 'response_format=verbose_json', 'timestamp_granularities[]=word'} <= set(fields)
    assert any('git+https://github.com/modelscope/FunASR.git' in s for s in commands)
    search = json.loads((output / f'search-{language}.json').read_text())
    entry, = [row for row in search if row['url'] == route]
    assert {'buzz empty srt', 'buzz 空字幕', 'timestamp_granularities'} <= set(entry['start_for'])


@pytest.mark.parametrize(('prefix', 'mirror'), [('en/', ''), ('', 'zh/')])
def test_local_speech_recipes_link_from_the_guides_and_mirror(output, tmp_path, prefix, mirror):
    from export_docs import export_documentation

    aliases = {'agent-integration': 'agent.html', 'home-assistant': 'home-assistant.html',
               'buzz': 'buzz.html'}
    export_documentation(output, tmp_path, aliases=aliases)
    agent = BeautifulSoup((tmp_path / mirror / 'agent.html').read_text(), 'html.parser')
    for slug, field in [('home-assistant', 'stt_library: funasr'), ('buzz', 'Word-level timings')]:
        filename = slug + '.html'
        assert agent.select_one(f'a[href="{filename}"]')
        for name in ('agent-integration', 'community'):
            page = BeautifulSoup((output / prefix / 'docs' / (name + '.html')).read_text(), 'html.parser')
            assert page.select_one(f'a[href="/{prefix}docs/{filename}"]')
        assert field in (tmp_path / mirror / filename).read_text()


@pytest.mark.parametrize(('language', 'product', 'pages'), [('en', 'en/', ''), ('zh', '', 'zh/')])
def test_caption_and_listening_examples_are_localized_and_searchable(output, language, product, pages):
    sample = 'https://funaudiollm-sensevoice-web.static.hf.space/?demo=video'
    if language == 'zh':
        sample += '&lang=zh'
    listening = f'https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang={language}'
    pages_root = SITE_ROOT.parents[1] / 'gh-pages-output'
    for path, selector in [
        (output / product / 'index.html', 'main'),
        (output / product / 'models.html', '#try-online'),
        (pages_root / pages / 'index.html', '.chapters'),
    ]:
        section = BeautifulSoup(path.read_text(), 'html.parser').select_one(selector)
        preview = sample if pages_root in path.parents else sample.replace(
            'https://funaudiollm-sensevoice-web.static.hf.space/', 'https://www.funasr.com/tools/sensevoice/')
        for url in (preview, listening):
            links = section.find_all('a', href=url)
            assert len(links) == 1 and links[0].get_text(strip=True), (path, url)

    track = sample.replace('demo=video', 'demo=stereo')
    for path in (output / product / 'models.html', pages_root / pages / 'index.html',
                 output / product / 'docs/python-api.html'):
        page = BeautifulSoup(path.read_text(), 'html.parser')
        url = track.replace('https://funaudiollm-sensevoice-web.static.hf.space/', 'https://www.funasr.com/tools/sensevoice/') if path.name == 'models.html' else track
        link, = page.find_all('a', href=url)
        assert link.get_text(strip=True), path
    rows = json.loads((output / f'search-{language}.json').read_text())
    models = next(row for row in rows if row['url'] == f'/{product}models.html')
    for query in ('sensevoice web', 'video captions', '视频字幕', 'jev 试听',
                  'stereo call', 'split channels', '分声道转写', '双声道录音'):
        assert query in models['start_for']
    for term in ('SenseVoice', 'SRT', 'VTT', 'Jev'):
        assert term in models['text']


@pytest.mark.parametrize(
    ('lang', 'prefix', 'query', 'use'),
    [('en', 'en/', 'sensevoice commercial use', 'paid apps'),
     ('zh', '', 'sensevoice 商用', '付费应用')],
)
def test_sensevoice_weight_license_is_findable(output, lang, prefix, query, use):
    route = f'/{prefix}blog/sensevoice-deployment-guide.html'
    home = BeautifulSoup((output / prefix / 'index.html').read_text(), 'html.parser')
    assert home.find('a', href=route + '#commercial-use')
    rows = json.loads((output / f'search-{lang}.json').read_text())
    result, = [r for r in rows if query in r.get('start_for', [])]
    assert result['url'] == route
    article = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    note = article.select_one('#commercial-use')
    assert use in note.get_text(' ', strip=True)
    assert 'SenseVoiceSmall' in note.blockquote.get_text()
    assert 'FunAudioLLM / FunASR' in note.blockquote.get_text()
    assert note.blockquote.find('a', href='https://huggingface.co/FunAudioLLM/SenseVoiceSmall')
    assert note.blockquote.find('a', href='https://github.com/QwenAudio/SenseVoice/blob/main/MODEL_LICENSE.md')
    assert not article.find('a', href='https://github.com/QwenAudio/SenseVoice/issues/334#issuecomment-5463240506')

@pytest.mark.parametrize(('lang', 'prefix', 'query'), [
    ('en', 'en/', 'hermes cli'),
    ('zh', '', 'hermes 语音消息'),
])
def test_hermes_agent_can_run_the_cli_for_recorded_voice_notes(output, lang, prefix, query):
    route = f'/{prefix}docs/agent-integration.html'
    page = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    article = page.select_one('article.docs-article')
    ecosystem = BeautifulSoup((output / prefix / 'ecosystem.html').read_text(), 'html.parser')
    assert ecosystem.select_one(f'a[href="{route}#hermes-agent"]')
    assert article.select_one('a[href="#hermes-agent"]')
    heading = article.select_one('h2#hermes-agent')
    check = heading.find_next_sibling('pre')
    command = shlex.split(check.get_text().splitlines()[-1])
    assert command == ['funasr', '--device', 'cpu', 'voice note.ogg']
    config = check.find_next_sibling('pre').get_text().splitlines()
    assert '  provider: funasr-cli' in config
    assert '  streaming: false' in config and '  streaming_stt: "off"' in config
    start = config.index('  providers:')
    assert config[start + 1:start + 4] == [
        '    funasr-cli:',
        '      type: command',
        '      command: ' + ' '.join(command[:-1] + ['{input_path}']),
    ]
    suffix = '' if lang == 'en' else '_zh'
    readme = (SITE_ROOT.parents[1] / f'README{suffix}.md').read_text(encoding='utf-8')
    assert f'./docs/agent_integration{suffix}.md#hermes-agent' in readme
    rows = json.loads((output / f'search-{lang}.json').read_text())
    assert [r['url'] for r in rows if query in r.get('start_for', [])] == [route]


@pytest.mark.parametrize(('lang', 'prefix', 'anchor', 'query'), [
    ('en', 'en/', 'gguf-voice-notes', 'hermes gguf'),
    ('zh', '', 'gguf-语音消息', 'hermes 粤语'),
])
def test_hermes_voice_notes_decode_opus_before_running_sensevoice(output, lang, prefix, anchor, query):
    route = f'/{prefix}docs/agent-integration.html'
    page = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    assert any(unquote(a['href']) == '#' + anchor for a in page.select('a[href]'))
    snippet = page.find(id=anchor).find_next_sibling('pre').get_text()
    assert '  provider: sv-gguf' in snippet and '    sv-gguf:' in snippet
    assert '      type: command' in snippet and '  streaming_stt: "off"' in snippet
    decode, transcribe = snippet.split('&&')
    assert 'ffmpeg ' in decode and '-i {input_path}' in decode
    assert '-ac 1 -ar 16000 {output_dir}/voice.wav' in decode
    assert 'llama-funasr-sensevoice' in transcribe and 'sensevoice-small-q8.gguf' in transcribe
    assert '-a {output_dir}/voice.wav' in transcribe
    rows = json.loads((output / f'search-{lang}.json').read_text())
    assert [r['url'] for r in rows if query in r.get('start_for', [])] == [route]


@pytest.mark.parametrize(('language', 'prefix'), [('zh', ''), ('en', 'en/')])
def test_download_subtitles_from_cli_or_http(output, language, prefix):
    cli = f'/{prefix}docs/command-line.html'
    http = f'/{prefix}docs/http-server.html'
    page = BeautifulSoup((output / cli.lstrip('/')).read_text(), 'html.parser')
    assert page.select_one('#vtt')
    assert page.find('a', href=http + '#http-subtitles')
    assert page.select_one('#mp4-to-srt')
    editor = 'https://funaudiollm-sensevoice-web.static.hf.space/?demo=edit'
    if language == 'zh':
        editor += '&lang=zh'
    assert page.find('a', href=editor)
    assert page.find('a', href='https://funaudiollm-sensevoice-web.static.hf.space/example/chapters.mp4')
    assert 'funasr chapters.mp4 --device cpu -f srt -o ./subs' in page.get_text()
    assert 'ffmpeg -n -i subs/chapters.srt subs/chapters.vtt' in page.get_text()
    assert 'funasr chapters.mp4 --device cpu -f vtt -o ./subs' in page.get_text()
    server = BeautifulSoup((output / http.lstrip('/')).read_text(), 'html.parser')
    assert server.select_one('#http-subtitles')
    text = server.get_text()
    for term in ('response_format=srt', 'response_format=vtt', 'application/x-subrip', 'text/vtt'):
        assert term in text
    search = json.loads((output / f'search-{language}.json').read_text())
    starts = {term: item['url'] for item in search for term in item.get('start_for', [])}
    assert starts['webvtt'] == starts['网页字幕'] == cli
    for term in ('mp4 to srt', 'mp4 转 srt', 'yt-dlp', '视频转字幕'):
        assert starts[term] == cli
    assert starts['srt api'] == starts['vtt api'] == starts['字幕接口'] == http


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_autoclip_download_and_local_editor(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/community.html').read_text(), 'html.parser')
    heading = page.select_one('.docs-article h2#autoclip')
    sample = page.select_one('.docs-article a[download="chapters.srt"]')
    assert heading and sample and sample.find_previous('h2') == heading
    actual = (output / sample['href'].lstrip('/')).read_bytes()
    assert actual == (SITE_ROOT / 'assets/workflows/chapters.srt').read_bytes()
    cues = actual.decode('utf-8').strip().split('\n\n')
    assert [cue.splitlines()[1] for cue in cues] == [
        '00:00:00,400 --> 00:00:01,900',
        '00:00:03,160 --> 00:00:08,740',
    ]
    assert ''.join(cue.splitlines()[2] for cue in cues) == '这并不是告别，这是一个篇章的结束，也是新篇章的开始。'
    root = 'https://funaudiollm-sensevoice-web.static.hf.space/'
    editor = root + ('?demo=edit' if prefix else '?demo=edit&lang=zh')
    for url in (editor, root + 'example/chapters.mp4'):
        link = heading.find_next('a', href=url)
        assert link and link.find_previous('h2') == heading


@pytest.mark.parametrize('language,prefix', [('en', 'en/'), ('zh', '')])
def test_textgen_and_ragflow_setup_paths(output, language, prefix):
    url = f'/{prefix}docs/community.html'
    page = BeautifulSoup((output / url.lstrip('/')).read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    rows = json.loads((output / f'search-{language}.json').read_text())
    routes = next(row['sections'] for row in rows if row['url'] == url)
    assert routes['textgen'] == routes['funasr_stt'] == 'textgen'
    heading = article.select_one('h2#textgen')
    assert heading and article.select_one('a[href="#textgen"]')
    repo = 'https://github.com/zhifu-gao/funasr_stt'
    link = heading.find_next('a', href=repo)
    assert link and link.find_previous('h2') == heading
    commands = heading.find_next('pre')
    assert commands.find_previous('h2') == heading
    assert commands.get_text().strip().splitlines() == [
        f'git clone {repo}.git extensions/funasr_stt',
        'python -m pip install -r extensions/funasr_stt/requirements.txt',
        'python server.py --extensions funasr_stt',
    ]
    assert 'Send automatically when the chat box is empty' in commands.find_next('p').get_text()
    assert routes['ragflow asr'] == 'ragflow'
    fix = article.select_one('a[href="https://github.com/infiniflow/ragflow/pull/24464"]')
    assert fix and fix.find_previous('h2')['id'] == 'ragflow'
    row = fix.find_parent('li').get_text()
    assert all(term in row for term in ('Chat', 'ASR', 'v1.1.0'))


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_whisperlivekit_live_captions_and_file_check(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/community.html').read_text(), 'html.parser')
    heading = page.select_one('.docs-article h2#whisperlivekit')
    assert heading and page.select_one('.docs-article a[href="#whisperlivekit"]')
    sample = heading.find_next('a', download='speech-sample.wav')
    assert sample and sample.find_previous('h2') == heading
    assert (output / sample['href'].lstrip('/')).is_file()
    cpu = sample.find_next('pre')
    file_example = cpu.find_next('pre')
    live = file_example.find_next('pre')
    assert live.find_previous('h2') == heading
    assert 'torch torchaudio --index-url https://download.pytorch.org/whl/cpu' in cpu.get_text()
    assert 'whisperlivekit[funasr]' in file_example.get_text()
    assert file_example.get_text().splitlines()[-1] == (
        f"wlk transcribe --backend funasr --language auto --format srt {sample['download']} -o sample.srt"
    )
    assert live.get_text(strip=True) == 'wlk --backend funasr --language auto --host 127.0.0.1'


@pytest.mark.parametrize('language,prefix', [('en', 'en/'), ('zh', '')])
def test_transcription_clients_use_the_right_base_url(output, language, prefix):
    route = f'/{prefix}docs/workflows.html'
    article = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser').select_one('.docs-article')
    section = article.find('h2', string=lambda s: s and 'AnythingLLM' in s)
    rows = section.find_next('table').select('tbody tr')
    assert [[cell.get_text(strip=True) for cell in row.select('td')] for row in rows] == [
        ['AnythingLLM', 'http://127.0.0.1:8000/v1', 'sensevoice'],
        ['Screenpipe', 'http://127.0.0.1:8000', 'sensevoice'],
    ]
    assert section.find_next('ul').select_one('a[download="speech-sample.wav"]')
    search = json.loads((output / f'search-{language}.json').read_text())
    starts = next(row['start_for'] for row in search if row['url'] == route)
    assert {'anythingllm', 'screenpipe'} <= set(starts)


@pytest.mark.parametrize('language,prefix', [('en', 'en/'), ('zh', '')])
def test_integration_search_links_open_the_recipe(output, language, prefix):
    rows = json.loads((output / f'search-{language}.json').read_text())
    routes = {row['url']: row for row in rows}
    community = routes[f'/{prefix}docs/community.html']
    workflows = routes[f'/{prefix}docs/workflows.html']
    for row in (community, workflows):
        article = BeautifulSoup((output / row['url'].lstrip('/')).read_text(), 'html.parser').select_one('.docs-article')
        for query, anchor in row['sections'].items():
            assert query in row['start_for']
            assert len(article.find_all(id=anchor)) == 1
    assert community['sections']['ragflow m4a'] == 'ragflow'
    assert workflows['sections']['n8n jev'] == 'n8n-jev'
    assert workflows['sections']['n8n'] != workflows['sections']['n8n jev']
    assert workflows['sections']['dify'] == ('dify-语音转文字' if language == 'zh' else 'dify-speech-to-text')
    article = BeautifulSoup((output / community['url'].lstrip('/')).read_text(), 'html.parser')
    recipe = article.select_one('h2#ragflow')
    assert recipe.find_next('a', href='https://github.com/infiniflow/ragflow/pull/24521').find_next('pre').get_text().strip() == (
        'ffmpeg -n -i "Voice Memo.m4a" -vn -ac 1 -ar 16000 -c:a pcm_s16le "Voice Memo.wav"'
    )


@pytest.mark.parametrize(('prefix', 'language', 'notes'), [
    ('en/', 'en', 'recorded-voice-notes'), ('', 'zh', '语音消息'),
])
def test_openclaw_download_matches_the_dictation_search_result(output, prefix, language, notes):
    from validate import _local_route

    route = f'/{prefix}docs/agent-integration.html'
    article = BeautifulSoup((output / route[1:]).read_text(), 'html.parser').select_one('.docs-article')
    index = json.loads((output / f'search-{language}.json').read_text())
    page = next(row for row in index if row['url'] == route)
    for query in ('openclaw', 'openclaw dictation', 'openclaw 听写'):
        assert page['sections'][query] == 'openclaw'
    assert page['sections']['openclaw voice notes'] == page['sections']['openclaw 语音消息'] == notes
    assert article.find(id=notes) and article.select_one(f'a[href="#{notes}"]')
    heading = article.select_one('#openclaw')
    base = 'https://www.funasr.com/downloads/openclaw/89a2b5853c72/'
    bundle = base + 'FunASR-OpenClaw.zip'
    assert heading.find_next('a', href=bundle)
    for href in (bundle, bundle + '.sha256', base + 'openclaw-funasr-0.1.0.tgz'):
        assert article.find('a', href=href)
        assert _local_route(href, route) is None
        assert _local_route(href + '.missing', route) is not None


@pytest.mark.parametrize(('prefix', 'language', 'pages'), [('en/', 'en', ''), ('', 'zh', 'zh/')])
def test_autogpt_voice_downloads(output, tmp_path, prefix, language, pages):
    from export_docs import export_documentation

    route = f'/{prefix}docs/agent-integration.html'
    index = json.loads((output / f'search-{language}.json').read_text())
    page = next(row for row in index if row['url'] == route)
    for query in ('autogpt', 'autogpt voice', 'autogpt 语音输入'):
        assert page['sections'][query] == 'autogpt'

    export_documentation(output, tmp_path, aliases={'agent-integration': 'agent.html'})
    for root, path in ((output, route[1:]), (tmp_path, pages + 'agent.html')):
        article = BeautifulSoup((root / path).read_text(), 'html.parser').select_one('.docs-article')
        heading = article.find('h2', id='autogpt')
        assert heading and article.select_one('a[href="#autogpt"]')
        commands = heading.find_next('pre').get_text()
        assert 'docker compose -f autogpt.yaml up --build --wait' in commands
        for name in ('autogpt.yaml', 'autogpt-frontend.yaml', 'funasr-stt.yaml'):
            link = next(a for a in article.select(f'a[download="{name}"]')
                        if a.find_previous('h2') == heading)
            href = link['href']
            asset = root / href[1:] if href.startswith('/') else (root / path).parent / href
            assert asset.resolve().is_relative_to(root.resolve())
            assert asset.read_bytes() == (SITE_ROOT.parents[1] / 'examples/openai_api' / name).read_bytes()


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_model_page_examples_use_a_real_sample_and_server_alias(output, prefix):
    page = BeautifulSoup((output / prefix / 'models.html').read_text(), 'html.parser')
    nano = page.select_one('pre[data-nano-cpu]').get_text()
    ast.parse(nano)
    assert 'device="cpu"' in nano and 'backend=' not in nano
    assert 'input="funasr-sample.wav"' in nano
    mlt = page.select_one('#fun-asr-mlt-nano')
    assert mlt.select_one('a[href="#sample-setup"]') and page.select_one('#sample-setup')
    code = mlt.find('pre').get_text()
    ast.parse(code)
    assert 'FunAudioLLM/Fun-ASR-MLT-Nano-2512' in code and 'device="cpu"' in code
    assert 'input="funasr-sample.wav"' in code and 'print(result[0]["text"])' in code
    assert page.select_one(f'a[href="/{prefix}docs/model-selection.html#vllm-checkpoint-paths"]')

    setup, request = [node.get_text() for node in page.select('pre[data-model-sample]')]
    sample = next((output / 'assets/audio').glob('speech-sample.*.wav'))
    download = f'curl -fsSL https://www.funasr.com/{sample.relative_to(output).as_posix()} -o funasr-sample.wav'
    assert setup.endswith(download) and request.startswith(download)
    server = page.select_one('pre[data-sensevoice-server]').get_text()
    assert '--host 127.0.0.1 --port 8000 --device cpu --model sensevoice' in server
    assert 'http://127.0.0.1:8000/v1/audio/transcriptions' in request
    assert '-F file=@funasr-sample.wav' in request and request.endswith('-F model=sensevoice')


@pytest.mark.parametrize(('prefix', 'language', 'anchor'), [
    ('en/', 'en', 'hermes-plugin'),
    ('', 'zh', 'hermes-插件'),
])
def test_hermes_plugin_download_and_profile(output, prefix, language, anchor):
    from validate import _local_route

    route = f'/{prefix}docs/agent-integration.html'
    index = json.loads((output / f'search-{language}.json').read_text())
    entry = next(item for item in index if item['url'] == route)
    for query in ('hermes plugin', 'hermes 插件', 'funasr-local', 'hermes funasr'):
        assert entry['sections'][query] == anchor
    assert entry['sections']['hermes cli'] == 'hermes-cli'
    page = BeautifulSoup((output / route[1:]).read_text(), 'html.parser')
    ecosystem = BeautifulSoup((output / prefix / 'ecosystem.html').read_text(), 'html.parser')
    assert route + '#' + anchor in {unquote(a['href']) for a in ecosystem.select('a[href]')}
    assert page.find(id='hermes-cli')
    plugin = page.find(id=anchor)
    bundle = 'https://www.funasr.com/downloads/hermes/a5b0bb24955a/FunASR-Hermes.zip'
    for href in (bundle, bundle + '.sha256'):
        assert plugin.find_next('a', href=href)
        assert _local_route(href, route) is None
        assert _local_route(href + '.missing', route) is not None
    server, install, config = [block.get_text() for block in plugin.find_next_siblings('pre', limit=3)]
    assert '--host 127.0.0.1 --port 8000 --device cpu --model sensevoice' in server
    assert 'sha256sum -c FunASR-Hermes.zip.sha256 &&' in install
    assert 'unzip -n FunASR-Hermes.zip' in install
    assert '    - funasr-local' in config and '  provider: funasr' in config
    assert '    model: sensevoice' in config and '    language: auto' in config
    assert 'providers:' not in config and 'command:' not in config


def test_self_hosted_sensevoice_is_limited_to_the_mounted_routes(output):
    from validate import _local_route

    root = 'https://www.funasr.com/tools/sensevoice/'
    for suffix in ('', '?lang=zh', '?demo=video', '?demo=stereo&lang=zh'):
        assert _local_route(root + suffix, '/') is None
    for suffix in ('missing.js', '?demo=other', '?extra=1', '#invalid'):
        assert _local_route(root + suffix, '/') is not None
    page = BeautifulSoup((output / 'voice/index.html').read_text(), 'html.parser')
    assert page.find('a', href=root + '?lang=zh')


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_yt_dlp_plugin_download(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/command-line.html').read_text(), 'html.parser')
    section = page.select_one('.docs-article #yt-dlp')
    url = 'https://www.funasr.com/assets/downloads/funasr-yt-dlp.zip'
    assert section and section.find_next('a', href=url)
    install = section.find_next('pre')
    assert '--create-dirs -o plugins/funasr-yt-dlp.zip ' + url in install.get_text()
    command = shlex.split(install.find_next('pre').get_text())
    assert command[command.index('--plugin-dirs') + 1] == 'plugins'
    assert command[command.index('--use-postprocessor') + 1] == 'FunASR:when=after_move'
    assert command[command.index('-o') + 1] == 'lesson.%(ext)s'
    module = 'yt_dlp_plugins/postprocessor/funasr.py'
    root = SITE_ROOT.parents[1]
    with zipfile.ZipFile(output / urlsplit(url).path.lstrip('/')) as archive:
        assert set(archive.namelist()) == {module, 'LICENSE'}
        assert archive.read(module) == (root / 'integrations/yt-dlp' / module).read_bytes()
        assert archive.read('LICENSE') == (root / 'LICENSE').read_bytes()
    language = 'en' if prefix else 'zh'
    rows = json.loads((output / f'search-{language}.json').read_text())
    row = next(x for x in rows if x['url'] == f'/{prefix}docs/command-line.html')
    assert row['sections']['yt-dlp'] == row['sections']['yt-dlp 字幕'] == 'yt-dlp'


@pytest.mark.parametrize('prefix', ['', 'en/'])
def test_streaming_vad_starter(output, prefix):
    page = BeautifulSoup((output / prefix / 'docs/streaming-vad.html').read_text(), 'html.parser')
    article = page.select_one('.docs-article')
    url = '/assets/downloads/funasr-vad.zip'
    link = article.find('a', href=url)
    assert link and link.find_next('pre') == article.find('pre')
    install, run = article.find('pre').get_text().strip().splitlines()
    assert {'funasr-onnx', 'onnxruntime', 'huggingface_hub', 'soundfile'} <= set(shlex.split(install))
    assert shlex.split(run) == ['python', 'demo_vad_online.py']
    for event in ('[[610, -1]]', '[[-1, 5530]]'):
        assert event in article.get_text()
    root = SITE_ROOT.parents[1]
    scripts = ('demo_vad_online.py', 'demo_vad_offline.py', '_vad_demo.py')
    with zipfile.ZipFile(output / url.lstrip('/')) as archive:
        assert sorted(archive.namelist()) == sorted('funasr-vad/' + n for n in (*scripts, 'LICENSE'))
        for script in scripts:
            source = 'runtime/python/onnxruntime/' + script
            assert archive.read('funasr-vad/' + script) == (root / source).read_bytes()
            assert article.find('a', href='https://github.com/modelscope/FunASR/blob/main/' + source)
        assert archive.read('funasr-vad/LICENSE') == (root / 'LICENSE').read_bytes()

@pytest.mark.parametrize('lang,prefix', [('zh', ''), ('en', 'en/')])
def test_sensevoice_trial_reuses_the_browser_recording_on_cpu(output, lang, prefix):
    route = f'/{prefix}blog/sensevoice-deployment-guide.html'
    page = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    trial = page.select_one('#try-sensevoice')
    assert trial is not None
    suffix = '?lang=zh' if lang == 'zh' else ''
    assert trial.find('a', href='https://www.funasr.com/tools/sensevoice/' + suffix)
    assert trial.find('a', href=f'/{prefix}docs/sensevoice-offline.html')
    assert trial.find('a', href='#sensevoice-python')
    audio = trial.select_one('audio[controls][preload="none"]')
    assert not audio.has_attr('autoplay')
    sample = trial.select_one('a[download]')
    assert sample['href'] == audio['src']
    clip = output / audio['src'].lstrip('/')
    assert clip.read_bytes() == (SITE_ROOT.parents[1] / 'runtime/llama.cpp/tests/sample.wav').read_bytes()
    web_assets = json.loads((SITE_ROOT / 'sensevoice-files.json').read_text())
    assert hashlib.sha256(clip.read_bytes()).hexdigest() == web_assets['web/assets/sample.wav']

    code = page.select_one('pre[data-example="sensevoice-cpu"]').get_text()
    tree = ast.parse(code)
    calls = {ast.unparse(node.func): node for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert {arg.arg: ast.literal_eval(arg.value) for arg in calls['AutoModel'].keywords}['device'] == 'cpu'
    options = {arg.arg: ast.literal_eval(arg.value) for arg in calls['model.generate'].keywords}
    assert options['input'] == sample['download'] and options['use_itn'] is True
    assert 'rich_transcription_postprocess' in calls
    tagged, clean = page.select_one('pre[data-example="sensevoice-output"]').get_text().strip().splitlines()
    assert tagged.startswith('<|zh|>') and tagged.endswith('<|withitn|>' + clean)
    assert clean == trial.select_one('blockquote').get_text(strip=True)
    for name in ('docs/index.html', 'deploy/index.html', 'blog/applications/index.html'):
        source = BeautifulSoup((output / prefix / name).read_text(), 'html.parser')
        assert source.find('a', href=re.compile('^' + re.escape(route) + '(?:#.*)?$'))


@pytest.mark.parametrize('lang,prefix', [('zh', ''), ('en', 'en/')])
def test_sensevoice_try_queries_open_the_sample(output, lang, prefix):
    entries = json.loads((output / f'search-{lang}.json').read_text())
    for query in ('try sensevoice', 'sensevoice browser', '在线转写', '音频转文字', 'sensevoice 在线体验'):
        entry, = [r for r in entries if query in r.get('start_for', [])]
        assert entry['url'] == f'/{prefix}blog/sensevoice-deployment-guide.html'
        assert entry['sections'][query] == 'try-sensevoice'


@pytest.mark.parametrize('language,prefix', [('en', 'en/'), ('zh', '')])
def test_xinference_final_captions(output, language, prefix):
    route = f'/{prefix}docs/community.html'
    page = BeautifulSoup((output / route.lstrip('/')).read_text(), 'html.parser')
    heading = page.select_one('.docs-article h2#xinference')
    assert heading and page.select_one('.docs-article a[href="#xinference"]')
    for path in ['workflows/xinference_srt.py', 'audio/speech-sample.wav']:
        link = heading.find_next('a', download=Path(path).name)
        assert link and link.find_previous('h2') == heading
        assert (output / link['href'].lstrip('/')).read_bytes() == (SITE_ROOT / 'assets' / path).read_bytes()
    launch = heading.find_next('pre')
    assert 'Fun-ASR-Nano-2512' in launch.get_text()
    assert '--model-uid nano' in launch.get_text() and '--realtime true' in launch.get_text()
    example = launch.find_next('pre')
    assert 'python xinference_srt.py speech-sample.wav --model-uid nano > speech.srt' in example.get_text()
    upstream = heading.find_next('a', href='https://github.com/xorbitsai/inference/pull/7035')
    assert upstream and upstream.find_previous('h2') == heading
    deploy = BeautifulSoup((output / prefix / 'deploy/realtime.html').read_text(), 'html.parser')
    assert deploy.select_one(f'a[href="{route}#xinference"]')
    search = json.loads((output / f'search-{language}.json').read_text())
    entry = next(row for row in search if row['url'] == route)
    assert 'xinference' in entry['start_for']
