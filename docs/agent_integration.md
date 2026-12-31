# FunASR Agent Integration

[中文](agent_integration_zh.md)

For a structured decision rather than a transcript, use the [local Jev Python contract](../examples/qwen_audio_jev/README.md#application-contract). Its output is indexed by question ID; it is not an HTTP transcription response.

Connect a speech application through the interface it actually needs: an HTTP
file-transcription request, a local MCP tool, desktop recording, or a local
subtitle pipeline. These paths do not share every model, option, or result field.
For direct in-process inference, use the [Python SDK](python_api.md).

[Dictate in AutoGPT with local SenseVoice](#autogpt).

Already using Ollama? [Dictate a message in Open WebUI](#open-webui).

[Dictate in Mandarin or Cantonese on Linux with Whispering](#whispering).

[Read a recording transcript in the Screenpipe timeline](#screenpipe).

Building a voice agent in Python? [Run Pipecat locally](#pipecat) without starting the HTTP server. [Decide when a LiveKit agent should reply](#livekit-agents).

[Search a recording with LangChain](#langchain)

[Use SenseVoice for Home Assistant Assist](home_assistant.md) with the Whisper app or a Linux CPU server.

[Add a selectable subtitle track to an MP4 with VideoCaptioner](#videocaptioner).

[Use Hermes Agent for voice notes](#hermes-agent) with the [local plugin](#hermes-plugin), the CLI or [GGUF](#gguf-voice-notes).

[Dictate with OpenClaw on a local CPU](#openclaw)

## HTTP server

**Terminal 1 · Install the HTTP server.** Start in an empty directory in a POSIX shell.
The PyPI package includes `funasr-server`. If PyTorch and torchaudio already work together in your
environment, start at the `pip install funasr` line.
For CUDA, choose matching builds from the [installation guide](installation/installation.md).

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch torchaudio
python -m pip install funasr fastapi uvicorn python-multipart
python -m pip check
```

Start SenseVoice on CPU. The first run downloads the recognizer and voice activity
detector. Keep this terminal running until you finish testing the client.

```bash
funasr-server --host 127.0.0.1 --device cpu --model sensevoice --port 8000
```

**Optional CUDA launch.** Stop the CPU process in terminal 1 before reusing its port.

```bash
funasr-server --host 127.0.0.1 --device cuda --model sensevoice --port 8000
```

Use `/v1/audio/transcriptions` for uploaded files, `/openapi.json` for the running
service schema, and `/docs` for its Swagger UI. This service `/docs` is not the
FunASR website's documentation directory. Health or model-list responses do not
replace a successful transcription with the intended model.

The packaged `funasr-server` and [example HTTP server](../examples/openai_api/README.md#api-contract)
have different defaults, aliases, and response schemas. Specify `model` in the
request as well as at startup. For English speech, check that `/v1/models`
lists `paraformer-en` before selecting it. SenseVoice HTTP display text has rich tags removed;
it is not a dedicated emotion/event output API. Nano and MLT-Nano language coverage
and timestamp paths must be selected through the [model guide](model_selection.md),
not inferred from the HTTP interface. For a custom packaged-server model, use
`--model-path` with the appropriate `--hub` and request `model=custom`; an
arbitrary model ID is not automatically a built-in `--model` alias.

[MOSS-Transcribe-Diarize](moss_transcribe_diarize.md) is a third-party OpenMOSS
model with its own deployment requirements. Its native anonymous speaker labels
do not require external VAD or an external speaker model; do not add those stages
or assume every client exposes all of its output.

The local server does not authenticate the placeholder SDK key below. Before
network access, add TLS, authentication, upload limits and rate limits according
to the [security guide](../examples/openai_api/SECURITY.md). CORS is not authentication.

## SDK and curl

**Terminal 2 · Transcribe a sample.** In the same directory, check the server
and download a public Mandarin recording as `sample.wav`. The download replaces a file
of that name. The final request sends the audio to the local service.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
```

```bash
curl -fsSL https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav -o sample.wav && \
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.wav \
  -F model=sensevoice \
  -F response_format=verbose_json
```

The `text` field should read `欢迎大家来体验达摩院推出的语音识别模型` or similar.
Punctuation may vary. Keep `model=sensevoice` in the request even when the server preloads SenseVoice.
To transcribe your own file, change `@sample.wav` in the final curl command and run only that request.

Use the activation commands below only if you created `.venv`. Otherwise, activate your own environment in each terminal.

In terminal 2, activate the same environment and install the OpenAI client.
Use the `sample.wav` downloaded above for the same request in Python.

```bash
. .venv/bin/activate
python -m pip install openai
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-development")
with open("sample.wav", "rb") as audio:
    result = client.audio.transcriptions.create(
        model="sensevoice",
        file=audio,
        response_format="verbose_json",
    )
print(result.text)
for segment in getattr(result, "segments", []):
    print(segment)
```

With SenseVoice, `verbose_json` requests speech intervals from VAD. It does not
enable diarization, recover rich tags or guarantee word alignment. The example
maps `sentence_info` to segments or returns an empty list. The packaged server
can supply coarse estimates. Both use seconds for segment times and audio
`duration` (0 if unavailable). Read the example's `inference_time` for processing
time. Use the [client result contract](../examples/openai_api/CLIENTS.md#response-formats)
before consuming timestamps. `json` and `text` are simpler response choices.
Speaker processing via `spk=true` belongs to the packaged API, not the example's
request schema; see [speaker labels and identity limits](speaker_emotion.md).

## Workflow integrations

Use a multipart HTTP node with method `POST`, the transcription endpoint, a
binary file field named `file`, and text fields `model` and `response_format`.
A file URL in the `file` field is not equivalent to uploading audio bytes.
For Dify/n8n running in a container, `localhost` means that container, not the
FunASR host; configure a reachable service address behind the intended gateway.

- [Transcribe a recording in Langflow](../examples/openai_api/WORKFLOWS.md#langflow)
- [Dify, n8n and webhook workers](../examples/openai_api/WORKFLOWS.md) provide request wiring examples.
- [JavaScript and TypeScript](../examples/openai_api/JAVASCRIPT.md) cover SDK and multipart clients.
- [Get segment timestamps with the Vercel AI SDK](../examples/openai_api/JAVASCRIPT.md#vercel-ai-sdk)
- [Postman](../examples/openai_api/POSTMAN.md) and the [smoke test](../examples/openai_api/smoke_test.py) check a deployed endpoint.
- [Gradio](../examples/openai_api/GRADIO.md) provides a browser upload/microphone example.
- [OpenAPI](../examples/openai_api/OPENAPI.md) distinguishes the checked-in example schema from the deployed packaged schema.

Register transcription as a tool in the host framework using these request and
result boundaries. The URL worker example does not implement a complete secure
downloader: add destination allowlists, private-network blocking, redirect
validation, size limits and timeouts before accepting untrusted URLs. Use the
client result contract above instead of assuming the workflow field table fits
both server implementations. These recipes are not proof that every framework version has
been integrated or that untrusted download URLs are safe.

## MCP server

**Repository scripts only.** The MCP, desktop input and subtitle examples below need
a checkout. From the directory containing `.venv`, fetch the current examples once and
record the revision. If you already have the repository, activate your environment
and open its root instead. Run the script from that root.

```bash
. .venv/bin/activate
git clone --depth 1 https://github.com/modelscope/FunASR.git FunASR-agent
cd FunASR-agent
git rev-parse HEAD
```

```bash
python examples/mcp_server/funasr_mcp.py
```

Prepare PyTorch and a compatible audio-feature backend using the installation
guide before attempting transcription. Installing the toolkit or completing an
MCP handshake alone does not verify model execution; this script does not need
a separate MCP SDK package. An MCP client launches it over stdio, not HTTP.
Configure absolute paths to the prepared Python environment and checkout:

```json
{
  "mcpServers": {
    "funasr": {
      "command": "/path/to/.venv/bin/python",
      "args": ["/path/to/FunASR-agent/examples/mcp_server/funasr_mcp.py"],
      "env": {
        "FUNASR_DEVICE": "cpu",
        "FUNASR_MODEL": "iic/SenseVoiceSmall"
      }
    }
  }
}
```

`transcribe_audio` accepts an existing local `audio_path` visible to the server,
including a read-only mounted path in a container. It does not accept URLs or
live streams. The first call may download and load weights. The language hints
are `auto`, `zh`, `yue`, `en`, `ja`, and `ko`; setting `FUNASR_MODEL` does not
change that tool schema or guarantee another model is compatible with its VAD path.

The result is formatted MCP `content` with `type=text`, optionally including
segments, not the HTTP response object. Top-level transcript rich tags are
removed; optional segment text is copied from model output. `FUNASR_DEVICE`
defaults to `cpu`, and `FUNASR_MODEL` defaults to `iic/SenseVoiceSmall`.
See the [MCP source and container setup](../examples/mcp_server/README.md) for
client configuration and filesystem mounts. Control which files the assistant
and server can access; a local tool is not a filesystem authorization boundary.

## AutoGPT

Dictate into the chat box of [self-hosted AutoGPT](https://github.com/Significant-Gravitas/AutoGPT).
The frontend sends the recording and up to 800 characters from the end of
your draft to SenseVoice on CPU. Review the result before sending it to
your chat model. Transcription needs no API key. Chat provider settings
stay separate.

**New installation.** Save [autogpt.yaml](../examples/openai_api/autogpt.yaml)
and [funasr-stt.yaml](../examples/openai_api/funasr-stt.yaml) in a new, empty
directory. Keep both filenames. On GitHub, use **Download raw file**.
Run these commands there with Docker Compose 2.20 or newer and port 3000 free.
The first start downloads the models and runs database migrations.
Keep the containers running while migrations finish.

```bash
docker compose -f autogpt.yaml up --build --wait --wait-timeout 1200
docker compose -f autogpt.yaml ps
```

Open `http://localhost:3000` and sign in or create a local account. Open a
chat with an empty draft, allow microphone access, record a sentence and
stop. Check the text in the input box. The web app listens on loopback
and the speech service has no published port. Use
`docker compose -f autogpt.yaml stop` to keep the data and stop both services.

**Already running the multi-service platform from source?** Use your existing
`autogpt_platform` directory and project name. Save
[autogpt-frontend.yaml](../examples/openai_api/autogpt-frontend.yaml) and
[funasr-stt.yaml](../examples/openai_api/funasr-stt.yaml) inside a new
`funasr-local/` subdirectory. The commands assume your original stack uses
`docker-compose.yml`. Keep any other existing overrides before the new file.

```bash
voice() { docker compose -f docker-compose.yml -f funasr-local/autogpt-frontend.yaml "$@"; }
voice up --build --no-deps --wait --wait-timeout 1200 funasr-stt &&
  voice up -d --no-build --no-deps frontend
```

To restore the old settings, run `docker compose -f docker-compose.yml up -d --no-deps --force-recreate frontend`
with your original files, then `voice stop funasr-stt`.

**If recording fails.** Use localhost or HTTPS for microphone access.
If AutoGPT asks you to record again, first check that the frontend uses
`TRANSCRIPTION_MODEL=sensevoice` and `TRANSCRIPTION_API_BASE_URL=http://funasr-stt:8967/v1`.
The frontend adds `/audio/transcriptions`. A wrong model can look like
an unreadable recording. The speech container includes FFmpeg for browser audio.
Set `FUNASR_HUB=hf` before starting the service to download from Hugging Face
instead of the default ModelScope.

## Hermes Agent

Choose **one** setup. Use the [local plugin](#hermes-plugin) for frequent messages or the [CLI](#hermes-cli) for occasional clips.

### Hermes CLI

Use the [FunASR CLI](cli.md) for occasional voice notes on a Linux CPU. Hermes calls
SenseVoice once per recording. You don't need a speech API key or a running server.

**Check one recording first.** Install [FFmpeg](https://ffmpeg.org/download.html) on the
gateway host. In a Python environment available to the gateway user, replace
`voice note.ogg` with a short recording of speech and run the following commands.

```bash
python -m pip install torch torchaudio funasr
funasr --device cpu "voice note.ogg"
```

The first run downloads the models. Check that you get the words you spoke.
To use Hugging Face instead of ModelScope, add `--hub hf` after `cpu` in both commands that run `funasr`.

**Connect Hermes.** Merge these settings into the active profile's `config.yaml`.
Remove any `stt.use_gateway: true` override. Keep `{input_path}` as written.
[Hermes fills in the file path](https://github.com/NousResearch/hermes-agent/blob/v1.1.2/speech/transcription/command.py#L89-L139)
and reads the transcript from standard output.

```yaml
stt:
  enabled: true
  provider: funasr-cli
  streaming: false
  providers:
    funasr-cli:
      type: command
      command: funasr --device cpu {input_path}
voice:
  streaming_stt: "off"
```

Restart the gateway and send a voice note. If the gateway cannot find `funasr`,
run `command -v funasr` in the working environment and put that absolute path
at the start of the command. [Silent clips can produce an empty-output error](https://github.com/NousResearch/hermes-agent/issues/132951).
For frequent messages, [keep SenseVoice loaded](#hermes-agent-with-local-sensevoice).
Audio is transcribed locally. Hermes may send the transcript to its configured language model.

### Hermes plugin

Use this provider for frequent voice messages or push-to-talk dictation. SenseVoice stays in memory between recordings. It transcribes each clip when recording stops. No speech API key is needed. These steps use Hermes Agent 1.1.2 or later, FFmpeg and Linux. Run Hermes and the server in the same network namespace.

**Start the server.** Use a separate Python environment. Skip the first command if you already have matching PyTorch and torchaudio packages. Keep the server running. The first start may download model weights.

```bash
python -m pip install torch torchaudio
python -m pip install -U funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --port 8000 --device cpu --model sensevoice
```

**Install the plugin.** [Download the plugin ZIP](https://www.funasr.com/downloads/hermes/a5b0bb24955a/FunASR-Hermes.zip) and its [SHA-256 checksum](https://www.funasr.com/downloads/hermes/a5b0bb24955a/FunASR-Hermes.zip.sha256). The ZIP contains [four source and documentation files](https://github.com/modelscope/FunASR/tree/13aee7228e1a244141705aabc647920fc8872819/integrations/hermes/funasr-local). Run the following from the download folder. If you use a named profile, first set `HERMES_HOME` to its directory. This leaves an existing installation untouched.

```bash
sha256sum -c FunASR-Hermes.zip.sha256 &&
(
  plugins="${HERMES_HOME:-$HOME/.hermes}/plugins"
  mkdir -p "$plugins" || exit 1
  if test -e "$plugins/funasr-local" || test -L "$plugins/funasr-local"; then
    echo "Existing funasr-local installation left unchanged." >&2
    exit 1
  fi
  unzip -n FunASR-Hermes.zip -d "$plugins"
)
```

**Choose the provider.** Merge the following fields into your profile's `config.yaml`, keeping other enabled plugins. Remove any old `stt.providers.funasr` command block and `stt.use_gateway: true` override. Either can take precedence over the plugin.

```yaml
plugins:
  enabled:
    - funasr-local
stt:
  enabled: true
  provider: funasr
  streaming: false
  funasr:
    model: sensevoice
    language: auto
voice:
  streaming_stt: "off"
```

Restart Hermes and send a short recording. For Cantonese, use `language: yue` or leave `auto` for mixed speech. If the server is unreachable, try `curl http://127.0.0.1:8000/health`. For another port, change the server's `--port` and run `hermes plugins config funasr-local` to match it.

The plugin reads the selected recording and sends it only to the local listener. Use a trusted server. Hermes can forward the transcript to its configured language model. To switch back, restore your previous speech settings and run `hermes plugins disable funasr-local`.

## OpenClaw

**Dictate in the Control UI.** Speak Mandarin, watch a draft appear and stop
to keep the corrected text in the composer. For an audio file you received,
skip the plugin and follow [recorded voice notes](#recorded-voice-notes).

[Download the CPU kit](https://www.funasr.com/downloads/openclaw/89a2b5853c72/FunASR-OpenClaw.zip)
([SHA-256](https://www.funasr.com/downloads/openclaw/89a2b5853c72/FunASR-OpenClaw.zip.sha256)).
It includes the Python server, a prebuilt plugin and a configuration example.
You need a working OpenClaw installation. The instructions below use Linux
with the Gateway and server in the same network namespace.

**Start the server.** Extract the entire archive. In the extracted
`FunASR-OpenClaw` folder, use a Python environment with matching PyTorch
and TorchAudio builds. The first run downloads several GB of models.

```sh
sha256sum -c SHA256SUMS
python -m pip install funasr torch torchaudio scipy "websockets>=11"
python start.py
```

Keep the terminal open. Wait for `WS server started at ws(s)://127.0.0.1:10095`
before recording. The server listens on loopback without authentication.
If you already run the native FunASR two-pass service, get
[just the plugin](https://www.funasr.com/downloads/openclaw/89a2b5853c72/openclaw-funasr-0.1.0.tgz).
An OpenAI Realtime or HTTP transcription URL speaks a different protocol.

**Install the experimental plugin.** Review the [source](../integrations/openclaw/README.md#compatibility)
and the archive first. The install command accepts local capabilities and can
replace an existing `funasr` plugin. Run it from a second terminal in the same folder.

```sh
openclaw plugins install ./openclaw-funasr-0.1.0.tgz --force --accept-capabilities
openclaw plugins inspect funasr --runtime --json
```

Check for `loaded` and `funasr` in `realtimeTranscriptionProviderIds`.
Merge these two settings from `dictation.json` into the existing configuration.
Keep other entries. A Gateway environment variable with the same name takes precedence.

```json
{
  "env": { "vars": { "FUNASR_WS_URL": "ws://127.0.0.1:10095" } },
  "talk": { "transcription": { "provider": "funasr" } }
}
```

Run `openclaw config validate --json` and reload the Gateway.
Select **FunASR Realtime Transcription** for dictation and grant microphone
access. Try “欢迎大家来体验达摩院推出的语音识别模型”. After Stop, check
that only one copy remains. If the provider is ready but the connection
fails, check the startup message and the Gateway's loopback address.
Sending the draft can pass its text to your configured language model.

**Test scope.** OpenClaw 2026.12.21 and Chrome on Linux, with a recording as
the microphone. The released composer and Gateway request handlers produced
multiple previews and one final transcript using a local CPU. This test used
an in-process connection in place of account login and network transport.

### Recorded voice notes

Transcribe **recorded voice notes** on the Gateway host. This uses OpenClaw's
[built-in audio handling](https://github.com/openclaw/openclaw/blob/v2026.12.21/docs/nodes/audio.md).
No plugin or speech API key is needed. [Live calls](../integrations/openclaw/README.md#compatibility) are experimental.

**Try a short recording first.** On the Gateway host, [install FunASR](#http-server)
and [FFmpeg](https://ffmpeg.org/download.html). For occasional notes, skip the server.
Run the command as the Gateway user to download the models and check the transcript.

```bash
funasr "voice note.ogg" -m sensevoice --device cpu -f text
```

Merge the following into the active OpenClaw config. Keep other media entries.
Put this entry first among those with the audio capability. If the service cannot
find `funasr`, set `command` to the absolute executable path in your environment.

```json
{
  "tools": {
    "media": {
      "audio": { "enabled": true },
      "models": [
        {
          "type": "cli",
          "command": "funasr",
          "args": ["{{AttachmentPath}}", "-m", "sensevoice", "--device", "cpu", "-f", "text"],
          "timeoutSeconds": 240,
          "capabilities": ["audio"]
        }
      ]
    }
  }
}
```

Run `openclaw config validate`, reload the Gateway and send a short note in a
private chat. Ask it to repeat the words. Keep `{{AttachmentPath}}` as one
argument. If another transcriber runs, check **`tools.media.models`** and
**`capabilities`**. Nesting the list under `audio` triggered auto-detection in our test.

**For frequent notes**, keep the [CPU server](#http-server) running on the same
host and in the same network namespace as the Gateway. Replace the single
`funasr` object inside `models` with this one. It uses curl to request plain text
and reuses the loaded model. Keep the server on loopback.

```json
{
  "type": "cli",
  "command": "curl",
  "args": [
    "-q", "-fsS", "--noproxy", "127.0.0.1",
    "-F", "file=@\"{{AttachmentPath}}\"",
    "-F", "model=sensevoice", "-F", "response_format=text",
    "http://127.0.0.1:8000/v1/audio/transcriptions"
  ],
  "timeoutSeconds": 240,
  "capabilities": ["audio"]
}
```

**Scope.** Both configurations passed validation with OpenClaw 2026.12.21.
Its media runtime transcribed a Mandarin Ogg/Opus file and an English WAV on
Linux CPU. We tested local files without connecting a messaging account.
Other configured providers may receive audio on fallback. Transcripts can go
to the agent's language model.

## LangChain

Search a voice note by keyword on CPU. From a [FunASR checkout](https://github.com/modelscope/FunASR) with Python 3.12 and [PyTorch and torchaudio](installation/installation.md), run the English demo. The first run downloads about 940 MB from ModelScope. No API key or server is needed.

```bash
python -m pip install funasr langchain-core
python examples/langchain/search_audio.py --query gold
```

On CPU, `gold` matched a speech region from 0.80 to 7.16 seconds. Add `--audio meeting.wav` and change the keyword to search your own recording. [Reuse the LangChain documents and search tool](https://github.com/modelscope/FunASR/tree/main/examples/langchain) to query the transcript without running ASR again. Times cover speech regions, not individual words.

## LiveKit Agents

A pause can happen in the middle of a sentence. Use Jev-Tiny on CPU to decide how long a [LiveKit Agents](https://github.com/livekit/agents) session should wait. The detector only needs audio. Keep your speech recognizer.

[Set up Tiny on CPU](https://github.com/QwenAudio/Qwen-Audio-Jev#try-tiny-on-cpu), then run these commands from the **Qwen-Audio-Jev** checkout. The replay needs no room, microphone or API key.

```bash
python -m pip install '.[hf]' livekit-agents livekit-plugins-silero
python examples/tasks/turn_completion/livekit_turn.py --checkpoint checkpoints/jev-tiny
```

With the same 200 ms of silence added, sample 4 scored 0.124 (`wait`) and sample 1 scored 0.998 (`reply`) in a CPU run. Add `--audio my.wav` for a 16 kHz mono PCM16 WAV up to 7.8 seconds.

[Connect the detector to AgentSession](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/tasks/turn_completion/README.md#livekit-agents). With local voice activity detection, a low score allows a longer pause. The session uses its normal silence timing if prediction fails or times out.

## Pipecat

Use [Pipecat](https://docs.pipecat.ai/api-reference/server/services/stt/funasr) to transcribe a complete utterance with
[SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice) in the same Python process. This CPU example
needs neither a microphone nor an HTTP server. Use a Python 3.11 or newer environment.
The first run downloads about 944 MB from Hugging Face, including an English recording.

```bash
python -m pip install "pipecat-ai[funasr]" torchaudio soundfile huggingface_hub
python -m pip check
```

Save the following as `transcribe.py` and run `python transcribe.py`.

```python
import asyncio
from pathlib import Path

import soundfile as sf
from huggingface_hub import snapshot_download
from pipecat.audio.utils import create_file_resampler
from pipecat.frames.frames import ErrorFrame, TranscriptionFrame
from pipecat.services.funasr.stt import FunASRSTTService


async def main():
    folder = snapshot_download("FunAudioLLM/SenseVoiceSmall")
    with sf.SoundFile(Path(folder) / "example/en.mp3") as clip:
        if clip.channels != 1:
            raise ValueError("Use a mono recording")
        audio = clip.read(dtype="int16")
        rate = clip.samplerate

    pcm = await create_file_resampler().resample(audio.tobytes(), rate, 16000)
    settings = FunASRSTTService.Settings(model=folder, language="en")
    stt = FunASRSTTService(device="cpu", settings=settings)
    async for frame in stt.run_stt(pcm):
        if isinstance(frame, ErrorFrame):
            raise RuntimeError(frame.error)
        if isinstance(frame, TranscriptionFrame):
            print(frame.text)


asyncio.run(main())
```

Look for “pieces of gold” at the end of the transcript. For your own short
recording, replace `Path(folder) / "example/en.mp3"` with a mono file path and set
`language` to the matching code or `"auto"`.

**Audio format.** Direct calls to `run_stt` take raw 16 kHz mono PCM16 bytes.
The example decodes the 48 kHz MP3 and resamples it once. For live audio, send
frames at the pipeline input rate and leave the service’s `sample_rate` unset.
Pipecat uses voice activity detection to delimit utterances and resamples each
segment for the model.

### Should the agent wait for the speaker?

SenseVoice can produce a transcript during a pause. To see when Pipecat actually sends it to the conversation, save [pipecat_turn.py](../examples/qwen_audio_jev/pipecat_turn.py) and [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) in one folder. Start there with matching CPU builds of PyTorch and TorchAudio. The example uses [Jev SDK](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/latest) and the [Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) weights (CC BY-NC-SA 4.0, noncommercial). No API key or language model is needed.

```bash
python -m pip install "pipecat-ai[funasr]" soundfile "qwen-audio-jev[hf] @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.6.4/qwen_audio_jev-0.6.4-py3-none-any.whl"
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir jev-tiny
python pipecat_turn.py speech-sample.wav --checkpoint ./jev-tiny
```

Each replay adds one second of silence. In our CPU run, the first four seconds ended at “语音。” with text but empty `stops` and `context`. The full 5.55 seconds ended at “语音识别模型。” and produced one context message. The script checks before shutdown, which can flush pending words. Try your own 16 kHz mono PCM16 Mandarin WAV with `--cut 3`. If you already have SenseVoiceSmall, add `--sensevoice /path/to/SenseVoiceSmall` to avoid the first download.

## Desktop voice input

With the HTTP server already running, use a second terminal in the prepared checkout:

```bash
python -m pip install sounddevice numpy pyperclip openai pynput
python examples/voice_input/funasr_input.py --server http://127.0.0.1:8000/v1 --model sensevoice
```

The script toggles recording, uploads WAV audio to the HTTP service, and copies
the transcript for pasting. Microphone permissions and audio-device support are
required; macOS may also require accessibility permissions, and Linux automatic
paste uses `xdotool`. Clipboard/paste behavior varies by desktop session.
The current `--lang` option is parsed but not forwarded to the transcription
request, so it is not an effective language control in this path.

A remote `--server` sends the recorded audio to that endpoint. Do not treat this
as an unconditional offline/privacy guarantee or a measured latency promise.
See [configuration](../examples/voice_input/README.md#配置选项) and the
[implementation](../examples/voice_input/funasr_input.py) before deployment.

### Open WebUI

**Dictate a message to Ollama.** Keep your current chat model and Ollama
connection. Open WebUI sends the recording to FunASR for transcription.
You can edit the text before sending it to your model.

1. Start the [SenseVoice CPU server](#http-server) and [transcribe the sample](#sdk-and-curl).
   The request must work from the **Open WebUI backend**. For containers, see Docker below.
   Keep FFmpeg and ffprobe available to the backend and FFmpeg on the FunASR host.
2. In the **admin** section of **Settings → Audio → Speech-to-Text**, set the
   following fields and save. OpenAI selects the API format. No cloud key is needed.

| Setting | Value when both processes run on the same host |
| --- | --- |
| Speech-to-Text Engine | OpenAI |
| API Base URL | `http://127.0.0.1:8000/v1` |
| API Key | `local` (placeholder for this private demo) |
| Request Format | Multipart Upload |
| STT Model | Type `sensevoice` even if the suggestion is `whisper-1` |

In **personal Settings → Audio**, choose **Default** if the engine selector is visible.
**Web API** bypasses FunASR. Turn off **Instant Auto-Send After Voice Transcription**.
Open a chat over HTTPS or localhost, click **Dictate**, allow microphone access,
say “Summarize my notes” and click **Confirm recording**. Check the draft before
sending. Open WebUI can retain recordings and transcripts on disk.

**Docker.** In a bridged container, `127.0.0.1` points to that container.
If both services already share a private Docker network and FunASR listens on
port 8000 there as `funasr`, use `http://funasr:8000/v1`. With the default
`open-webui` container name, test from the host directory containing `sample.wav`.

```bash
docker exec -i open-webui curl -fsS http://funasr:8000/v1/audio/transcriptions \
  -F model=sensevoice -F 'file=@-;filename=sample.wav' < sample.wav
```

Look for a `text` field. The server ignores the placeholder key. Keep port 8000
unpublished. For a host-only server, `host.docker.internal` alone may not reach
loopback. Use an [authenticated private gateway](../examples/openai_api/SECURITY.md)
and its key if the backend is on another network.

**If dictation fails**, check the FunASR log. For **404**, end the base URL at
`/v1` without a trailing slash. Open WebUI appends `/audio/transcriptions`.
For **422**, choose Multipart Upload so the request includes the `file` field.

We tested the [Open WebUI 0.14.3 backend functions](https://github.com/open-webui/open-webui/blob/dd63cdd5ee1124ca10ac73bdea8fae7744dc5be5/backend/open_webui/routers/audio/__init__.py#L914-L977)
with a browser WebM/Opus recording and local SenseVoice on CPU, both directly
and after MP3 conversion. The check covered HTTP and inference only.

### Chatbox 1.25.0

To dictate directly into [Chatbox 1.25.0](https://github.com/chatboxai/chatbox/releases/tag/v1.25.0),
run the SenseVoice HTTP server above on the same computer. You can skip the
clipboard script and its dependencies.

1. Add a custom OpenAI-compatible provider. Set **API Host** to `http://127.0.0.1:8000/v1`. Leave **Improve Network Compatibility** off for a direct connection. If a key is required, use a placeholder such as `local-test` only for this local server without authentication.
2. Manually add model ID `sensevoice` with type **Speech recognition**. In the voice input settings, select this provider and model for **Speech recognition**. If the model is missing, check its type.
3. Turn off **Correct recognition errors with AI** to keep the transcript out of the correction model. Allow microphone access, record a short phrase and check the draft before sending. Sending a message still shares its text with the selected chat model.

[Chatbox appends `/audio/transcriptions`](https://github.com/chatboxai/chatbox/blob/v1.25.0/src/shared/models/transcription.ts)
to the host. If you see a 404, check that the host ends in `/v1` and that
the server receives `POST /v1/audio/transcriptions`.

### Whispering

For [Whispering 7.11.0](https://github.com/EpicenterHQ/epicenter/releases/tag/v7.11.0) on Linux,
[start the SenseVoice CPU server](#http-server) on the same computer and leave it running.
The built-in Speaches option connects directly to FunASR. You can skip the
Speaches installation and use this local server without an API key.

1. In **Settings → Transcription**, set **Transcription Service** to **Speaches**.
2. Set **Base URL** to `http://127.0.0.1:8000`, **Model ID** to `sensevoice` and **Output Language** to **Auto**.
3. Leave cloud transformations off to keep the transcript local. Allow microphone access, record a short phrase in Mandarin or Cantonese, then stop and check the text before pasting.

[Whispering 7.11.0 appends `/v1/audio/transcriptions`](https://github.com/EpicenterHQ/epicenter/blob/v7.11.0/apps/whispering/src/lib/services/isomorphic/transcription/self-hosted/speaches.ts#L28-L53).
If you get a 404, remove any trailing slash or `/v1` from **Base URL**.

### AIRI with local SenseVoice

Use AIRI's **OpenAI Compatible** transcription provider on the same computer as
[SenseVoice](https://github.com/QwenAudio/SenseVoice). For a browser client, stop the
earlier server and restart it with the exact origin of your trusted AIRI page.
Replace `http://localhost:5173` with its scheme, host and port, without a path or trailing slash.

```bash
funasr-server --host 127.0.0.1 --port 8000 --device cpu --model sensevoice \
  --cors-origin http://localhost:5173
```

1. In **Settings → Providers → Transcription**, open **OpenAI Compatible**.
2. Under **Advanced**, set **Base URL** to `http://127.0.0.1:8000/v1/`. Keep the final slash.
3. Enter `local-development` in **API Key** for this local server. It is a placeholder. Never enter a cloud key here.
4. Type `sensevoice` in the provider's model field. In the transcription playground, allow microphone access, record a short sentence and stop to see the transcript.
5. In **Hearing → Speech recognition**, enable Hearing and select the same provider. Check that the model is still `sensevoice`.

An empty model list is expected in this [AIRI provider](https://github.com/moeru-ai/airi/blob/3b5e996bbdd7aee6e2ad424dbcf976d024e70829/packages/provider-inference/src/providers/cloud/openai-audio/index.ts).
If the model resets to `whisper-1`, set it in the provider settings and reopen
[Speech recognition](https://github.com/moeru-ai/airi/blob/3b5e996bbdd7aee6e2ad424dbcf976d024e70829/packages/stage-pages/src/pages/settings/modules/hearing/transcriber.vue).
If curl works but the browser fails, compare the page origin with `--cors-origin`.
`localhost` and `127.0.0.1` count as different hosts.

If the playground shows text but Hearing stays blank, drag **Confidence Threshold** all the way left to **Disabled**.
SenseVoice returns segments without Whisper confidence scores, so [AIRI's filter](https://github.com/moeru-ai/airi/blob/3b5e996bbdd7aee6e2ad424dbcf976d024e70829/packages/stage-ui/src/stores/modules/hearing.ts#L100-L121) can drop the entire sentence.

### Screenpipe

Start the [SenseVoice HTTP server](#http-server) on the same computer. Grant Screenpipe recording permission and enable audio capture.

1. In **Settings → Recording → Transcription engine**, select **OpenAI Compatible**.
2. Set **API Endpoint** to `http://127.0.0.1:8000`. Screenpipe appends the request path, so adding `/v1` here causes a 404. Leave **API Key** blank and enter `sensevoice` as the model.
3. Leave **Send raw WAV audio (instead of MP3)** unchecked to use the default MP3 format. Click [**Test and enable**](https://github.com/screenpipe/screenpipe/blob/25bfae6094f6c44d6f859b341b311b1193eaf610/apps/screenpipe-app-tauri/components/settings/recording-settings.tsx#L2949-L3098) and wait for **OpenAI Compatible enabled**. The test sends one second of silence, so an empty transcript is expected.
4. Record a sentence and wait for background transcription. In [Timeline](https://github.com/screenpipe/screenpipe/blob/25bfae6094f6c44d6f859b341b311b1193eaf610/apps/screenpipe-app-tauri/components/rewind/timeline.tsx#L1557-L1569), go to the recording time and click the subtitle bar below the top navigation to see the transcript in the **Audio** panel.

### Hermes Agent with local SenseVoice

For recorded clips, run Hermes Agent and the CPU server above on the same machine.
First check that the curl example returns text. Merge these fields into the active
Hermes profile's `config.yaml`. Keep other settings under `stt` and `voice`.

```yaml
stt:
  enabled: true
  provider: openai
  streaming: false
  language: ""
  openai:
    base_url: http://127.0.0.1:8000/v1
    api_key: ""
    model: sensevoice
    language: ""
voice:
  streaming_stt: "off"
```

Restart the client and send a short voice note. Look for `POST /v1/audio/transcriptions`
on the local server. The `openai` provider uses the [compatible file API](https://github.com/NousResearch/hermes-agent/blob/53720f7b72ac521dec0d24e3320e955a7ef800cc/speech/transcription/cloud.py#L154-L218).
With a loopback address and an empty key, [Hermes supplies a placeholder](https://github.com/NousResearch/hermes-agent/blob/53720f7b72ac521dec0d24e3320e955a7ef800cc/speech/transcription/cloud.py#L480-L493).
Keep any cloud key out of this block.

If the server receives no request, remove an old `stt.use_gateway: true` setting from this profile.
It [overrides the provider selection](https://github.com/NousResearch/hermes-agent/blob/53720f7b72ac521dec0d24e3320e955a7ef800cc/tools/tool_backend_helpers.py#L275-L290).
Keep [live transcription](https://github.com/NousResearch/hermes-agent/blob/53720f7b72ac521dec0d24e3320e955a7ef800cc/apps/docs/content/en/user-guide/features/voice-mode.md#L233-L254) off for this file endpoint.
An empty language setting still inherits `HERMES_LOCAL_STT_LANGUAGE` if set.
Local transcription only covers the audio step. Hermes may send the resulting text to its configured language model.

#### GGUF voice notes

For occasional voice notes, Hermes Agent can run SenseVoice directly on a Linux x64 CPU.
Each clip starts a process. For frequent requests, the HTTP setup above keeps the model loaded.

1. Put `llama-funasr-sensevoice` from the [Linux x64 archive](https://github.com/modelscope/FunASR/releases/tag/runtime-llamacpp-v0.2.6) in `~/bin/` and [`sensevoice-small-q8.gguf`](https://huggingface.co/FunAudioLLM/SenseVoiceSmall-GGUF) in `~/models/`.
2. Check that the account running Hermes can execute both the binary and `ffmpeg`.
3. Merge this [command provider](https://github.com/NousResearch/hermes-agent/blob/4f19896848cf7d09d934ec99c12f1c2e6c7de6ec/speech/transcription/command.py#L89-L137) into the active profile’s `config.yaml`, remove any `stt.use_gateway: true` override and restart the gateway.

```yaml
stt:
  enabled: true
  provider: sv-gguf
  streaming: false
  providers:
    sv-gguf:
      type: command
      command: >-
        ffmpeg -nostdin -loglevel error -i {input_path} -vn -ac 1 -ar 16000 {output_dir}/voice.wav &&
        "$HOME/bin/llama-funasr-sensevoice" -m "$HOME/models/sensevoice-small-q8.gguf"
        -a {output_dir}/voice.wav
voice:
  streaming_stt: "off"
```

Try a short Cantonese voice note. For Ogg or WebM with Opus audio, FFmpeg decodes a
temporary WAV before recognition. If you see `read audio failed`, check that `-a` points
to the WAV. Hermes reads the transcript from standard output and can send the text to your configured language model.

## Subtitle generation

[Import a video in Buzz and export SRT or VTT](buzz.md) with the local CPU server. Use segment timing for reading or [enable word timings for editing](buzz.md#buzz-word-timings).

The subtitle script in this repository runs `AutoModel` locally. From the prepared
checkout, with local input files and a suitable inference environment:

```bash
python examples/subtitle/generate_subtitle.py video.mp4
python examples/subtitle/generate_subtitle.py meeting.wav --spk
python examples/subtitle/generate_subtitle.py podcast.mp3 --format vtt
python examples/subtitle/generate_subtitle.py audio.wav --device cpu
```

The default device is CUDA; the last command explicitly selects CPU. The default
model is SenseVoiceSmall with VAD and punctuation. This fixed pipeline is not a
generic recipe for arbitrary models. `--spk` adds
CAM++ anonymous labels, not verified identities. `--format` selects SRT or VTT;
`--output` chooses a path, and existing output files are overwritten. Choose a
new output path when preserving prior subtitles. `--lang` passes a non-auto language hint to generation.
`--max-single-segment-time` is in milliseconds, with current default `60000`.

`--segment-mode readable` groups display cues without rewriting recognized
text or punctuation; `sentence` retains raw model sentence grouping. Neither
mode fixes punctuation errors or guarantees phonetic boundaries. Check actual
timestamp availability and playback against the original audio: a missing timing
result can fall back to a zero-duration `(0, 0)` interval, not a validated subtitle.
Input decoding,
model/dependency loading and GPU capacity still require environment-specific
validation. See [subtitle options](../examples/subtitle/README.md#options) and
the [speaker guide](speaker_emotion.md) for output interpretation.

### VideoCaptioner

Start [SenseVoice on CPU](#http-server) on this computer. In a second terminal, use a separate Python 3.12 environment with [FFmpeg](https://ffmpeg.org/download.html) and `ffprobe` on your PATH. The [VideoCaptioner CLI](https://pypi.org/project/videocaptioner/) sends audio to the local server with these flags. Keep `local` as the placeholder key. No cloud account or repository checkout is needed.

Start with a short `clip.mp4` with **one audio track and no subtitles**. Use fresh output names for both commands. Existing files are overwritten.

```bash
python -m pip install videocaptioner
videocaptioner transcribe clip.mp4 --asr whisper-api \
  --whisper-api-base http://127.0.0.1:8000/v1 --whisper-api-key local \
  --whisper-model sensevoice -o clip.local.srt
```

Play the video with `clip.local.srt` and correct the text and timing. If SenseVoice returns only text, FunASR estimates cue times from the duration and text length. A cue can span a pause. Then embed the corrected SRT without running recognition again.

```bash
videocaptioner synthesize clip.mp4 -s clip.local.srt --subtitle-mode soft -o clip.subtitled.mp4
```

Open `clip.subtitled.mp4` in a player that supports MP4 subtitles and toggle the track in the subtitles menu. In a Linux test with VideoCaptioner 1.4.2, a 5.6-second clip produced a separate `mov_text` track. With two audio tracks, transcription used the first but the output kept only the second, marked as default.
