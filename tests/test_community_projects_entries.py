import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_recent_merged_voice_input_integrations_are_listed():
    english = (ROOT / "docs/community_projects.md").read_text()
    chinese = (ROOT / "docs/community_projects_zh.md").read_text()

    for text in [english, chinese]:
        assert "crosswk/SayIt" in text
        assert "crosswk/SayIt/pull/23" in text
        assert "LeonardNJU/VocoType-linux" in text
        assert "LeonardNJU/VocoType-linux/pull/32" in text


def test_recent_merged_subtitle_integrations_are_listed():
    english = (ROOT / "docs/community_projects.md").read_text()
    chinese = (ROOT / "docs/community_projects_zh.md").read_text()

    for text in [english, chinese]:
        assert "buxuku/SmartSub" in text
        assert "renderer/components/resources/FunasrModelSection.tsx" in text
        assert "buxuku/SmartSub/pull/392" in text


def test_recent_merged_discovery_lists_are_listed():
    english = (ROOT / "docs/community_projects.md").read_text()
    chinese = (ROOT / "docs/community_projects_zh.md").read_text()

    for text in [english, chinese]:
        assert "WangRongsheng/awesome-LLM-resources" in text
        assert "WangRongsheng/awesome-LLM-resources/pull/162" in text


def test_speech_to_speech_release_recipe_uses_the_native_handler():
    revision = "9e2ed1099190a4e4bc8a972b4a3488949ff1b9f6"
    for suffix in ("", "_zh"):
        text = (ROOT / f"docs/community_projects{suffix}.md").read_text()
        assert 'id="speech-to-speech"' in text
        assert "https://github.com/huggingface/speech-to-speech/pull/319" in text
        assert "https://pypi.org/project/speech-to-speech/" in text
        assert 'python -m pip install "speech-to-speech[sensevoice]"' in text
        assert "speech-to-speech serve --stt sense-voice" in text
        assert "--sense_voice_stt_device cpu" in text
        assert "--sense_voice_stt_model_name FunAudioLLM/SenseVoiceSmall" in text
        assert "--help" in text
        assert "python transcribe.py speech-sample.wav --language zh" in text
        assert "examples/speech_to_speech/transcribe.py" in text
        assert (ROOT / "examples/speech_to_speech/transcribe.py").is_file()
        readme = (ROOT / f"README{suffix}.md").read_text()
        assert f"./docs/community_projects{suffix}.md#speech-to-speech" in readme
    row = next(line for line in (ROOT / "docs/community_growth_20k.md").read_text().splitlines()
               if "`huggingface/speech-to-speech#319`" in line)
    assert revision in row and "Merged" in row and "1.1.0 wheel" in row
    assert "Wait for maintainer review" not in row


def test_recorded_voice_notes_use_the_audio_capability_and_plain_text():
    for suffix in ("", "_zh"):
        entry = f"./docs/agent_integration{suffix}.md#openclaw"
        assert entry in (ROOT / f"README{suffix}.md").read_text(encoding="utf-8")
        text = (ROOT / f"docs/agent_integration{suffix}.md").read_text(encoding="utf-8")
        section = text.split("## OpenClaw\n", 1)[1].split("\n## ", 1)[0]
        heading = "### 语音消息" if suffix else "### Recorded voice notes"
        section = section.split(heading, 1)[1]
        config, resident = [json.loads(block) for block in re.findall(
            r"```json\n(.*?)\n```", section, re.DOTALL
        )]
        media = config["tools"]["media"]
        assert media["audio"] == {"enabled": True}
        cli, = media["models"]
        assert cli["command"] == "funasr"
        assert cli["args"] == ["{{AttachmentPath}}", "-m", "sensevoice", "--device", "cpu", "-f", "text"]
        assert resident["command"] == "curl"
        assert resident["args"][-1] == "http://127.0.0.1:8000/v1/audio/transcriptions"
        assert 'file=@"{{AttachmentPath}}"' in resident["args"]
        assert "response_format=text" in resident["args"]
        for model in (cli, resident):
            assert model["type"] == "cli"
            assert model["capabilities"] == ["audio"]


def test_openclaw_entrypoints_identify_the_experimental_local_build():
    for suffix, marker in (("", "experimental"), ("_zh", "实验性"), ("_ar", "تجريبية")):
        text = (ROOT / f"README{suffix}.md").read_text(encoding="utf-8")
        entry = next(line for line in text.splitlines() if "integrations/openclaw/" in line)
        assert "integrations/openclaw/#compatibility" in entry
        assert marker in entry
        assert "SDK" not in entry.split("#compatibility)", 1)[1].split("·", 1)[0]


def test_openclaw_local_install_and_server_verification():
    text = (ROOT / "integrations/openclaw/README.md").read_text()
    compatibility = text.split("## Compatibility", 1)[1].split("\n## ", 1)[0]
    assert "2026-10-31" in compatibility
    assert "closed without merging" in compatibility
    assert "https://github.com/openclaw/openclaw/pull/118977" in compatibility
    assert "openclaw/plugin-sdk/websocket-runtime" in compatibility
    assert "npm or ClawHub" in compatibility
    assert "A live carrier call" in compatibility
    assert "FUNASR_TEST_PORT=10095 npm test" in text
    package = json.loads((ROOT / "integrations/openclaw/package.json").read_text())
    assert package["openclaw"]["build"]["openclawVersion"] in compatibility
    archive = f"{package['name']}-{package['version']}.tgz"
    assert f"plugins install ./{archive} --force --accept-capabilities" in text
    assert "plugins inspect funasr --runtime --json" in text
    config = json.loads(text.split("```json\n", 1)[1].split("```", 1)[0])
    streaming = config["plugins"]["entries"]["voice-call"]["config"]["streaming"]
    assert streaming["enabled"] and streaming["provider"] == "funasr"
    assert streaming["providers"]["funasr"]["baseUrl"] == "ws://127.0.0.1:10095"
    assert "278 input packets" in text and "seven partial updates" in text


def test_openclaw_growth_record_keeps_history_and_current_disposition_separate():
    text = (ROOT / "docs/community_growth_20k.md").read_text()
    section = text.split("### 2026-08-16 OpenClaw", 1)[1].split("\n### ", 1)[0]
    assert "154 successful, 39 skipped" in section
    assert "2026-10-31 disposition" in section
    assert "closed without merging" in section
    assert "#issuecomment-6542645321" in section
    assert "not a merged integration or adoption result" in section


def test_openmaic_connects_the_asr_slot_to_a_local_provider():
    for suffix in ("", "_zh"):
        text = (ROOT / f"docs/community_projects{suffix}.md").read_text()
        guide = text.split("## OpenMAIC", 1)[1].split("\n## ", 1)[0]
        assert "(#openmaic)" in text
        assert "funasr-server --host 127.0.0.1 --port 8000 --model sensevoice --device cpu" in guide
        assert """```yaml
providers:
  localasr:
    preset: funasr-asr
    baseUrl: http://127.0.0.1:8000/v1
slots:
  asr: localasr:sensevoice
```""" in guide
        assert "openmaic.yml" in guide
        assert "OpenMAIC#funasr-local-asr" not in text


def test_ragflow_guide_uses_server_ids_and_the_go_provider():
    for suffix in ("", "_zh"):
        text = (ROOT / f"docs/community_projects{suffix}.md").read_text()
        guide = text.split("## RAGFlow", 1)[1].split("\n## ", 1)[0]
        assert "(#ragflow)" in text
        assert "funasr-server --host 127.0.0.1 --port 8000 --model sensevoice --device cpu" in guide
        assert "/v1/audio/transcriptions -F model=sensevoice -F file=@speech-sample.wav" in guide
        assert "SenseVoiceSmall" in guide and "HTTP 400" in guide
        assert "internal/entity/models/funasr.go" in guide
        assert "rag/llm/sequence2txt_model.py" not in text


def test_voxtype_uses_one_off_gguf_models_in_both_languages():
    for suffix in ("", "_zh"):
        text = (ROOT / f"docs/community_projects{suffix}.md").read_text()
        guide = text.split("## Voxtype\n", 1)[1].split("\n## ", 1)[0]
        assert "(#voxtype)" in text
        assert "peteonrails/voxtype/releases/tag/v2.0.0" in guide
        assert "model=paraformer-zh-Q8_0.gguf" in guide
        assert "voxtype setup migrate" in guide
        block, = re.findall(r"```bash\n(.*?)\n```", guide, re.S)
        assert block.splitlines() == [
            "model=SenseVoiceSmall-Q8_0.gguf",
            'voxtype setup --download --model "$model"',
            'voxtype --model "$model" --gguf-backend cpu transcribe --plain speech-sample.wav',
        ]


def test_autoclip_original_video_and_edited_clip_have_separate_subtitles():
    for suffix in ("", "_zh"):
        text = (ROOT / f"docs/community_projects{suffix}.md").read_text()
        guide = text.split("## AutoClip\n", 1)[1].split("\n## ", 1)[0]
        assert "(#autoclip)" in text.split("## ", 1)[0]
        assert "zhouxiaoka/autoclip/releases/tag/v1.8.4" in guide
        assert "SenseVoice" in guide
        assert "example/chapters.mp4" in guide
        assert "web-pages/product-site/assets/workflows/chapters.srt" in guide
        assert ("成片" if suffix else "edited clip") in guide

def test_openclaw_dictation_uses_the_local_realtime_provider():
    for suffix in ("", "_zh"):
        text = (ROOT / f"docs/agent_integration{suffix}.md").read_text(encoding="utf-8")
        section = text.split("## OpenClaw\n", 1)[1].split("\n## ", 1)[0]
        snippets = re.findall(r"```json\n(.*?)\n```", section, re.DOTALL)
        assert len(snippets) == 3
        assert json.loads(snippets[0]) == {
            "env": {"vars": {"FUNASR_WS_URL": "ws://127.0.0.1:10095"}},
            "talk": {"transcription": {"provider": "funasr"}},
        }
        assert "python start.py" in section
        assert "openclaw plugins install ./openclaw-funasr-0.1.0.tgz" in section
        assert "openclaw config validate --json" in section
        assert "WS server started" in section


def test_openclaw_cpu_launcher_keeps_the_server_on_loopback(monkeypatch):
    import runpy
    import sys

    script = ROOT / "integrations/openclaw/start.py"
    server = ROOT / "runtime/python/websocket/funasr_wss_server.py"
    launch = runpy.run_path(str(script))["main"]
    calls = []
    monkeypatch.setattr(sys, "argv", [str(script)])
    monkeypatch.setattr(runpy, "run_path", lambda path, run_name: calls.append((path, run_name)))
    launch()
    assert calls == [(str(server), "__main__")]
    assert sys.argv[1:] == ["--host", "127.0.0.1", "--port", "10095", "--ngpu", "0", "--device", "cpu", "--certfile", ""]
