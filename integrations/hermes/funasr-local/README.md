# Local voice messages for Hermes Agent

[简体中文](README.zh-CN.md)

Send Hermes a voice note or finish a push-to-talk recording. The `funasr`
speech provider returns the transcript from a FunASR server on the same
machine. The server keeps the model loaded between messages. No speech API
key is required. This plugin processes complete recordings and has no live
partial transcripts.

## 1. Start the speech server

Install FFmpeg. Use a separate Python environment for the server so its
PyTorch packages stay independent of Hermes. If you have a matching pair of
PyTorch and torchaudio packages, skip the first line.

```sh
python -m pip install torch torchaudio
python -m pip install -U funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --port 8000 --device cpu --model sensevoice
```

Keep the process running. The server may download weights on first use.
Check `curl http://127.0.0.1:8000/health` in another terminal. Wait for
`status` to be `ok` and check the `models_loaded` list. If Hermes runs in
a container, run the server in the same network namespace.

## 2. Select the provider

In the active Hermes profile (Hermes Agent 1.1.2 or later), review the
plugin source and run

```sh
hermes plugins install 'modelscope/FunASR#integrations/hermes/funasr-local' --enable
```

If you already have a source checkout, you can also install from disk.
Review the code first, then run these commands at the FunASR repository
root for a fresh install in the default profile. For a named profile,
point `HERMES_HOME` at its directory first.

```sh
plugins="${HERMES_HOME:-$HOME/.hermes}/plugins"
mkdir -p "$plugins"
test ! -e "$plugins/funasr-local" && cp -R integrations/hermes/funasr-local "$plugins/"
```

For a manual install, add `funasr-local` to the existing `plugins.enabled`
list in the profile's `config.yaml`. Keep other enabled plugins.

```yaml
plugins:
  enabled:
    - funasr-local
```

For a different
port, use `hermes plugins config funasr-local` and set `port` to the same
integer as the server. Merge the following settings into the profile's
`config.yaml`. Remove any `stt.use_gateway: true` override or previous
`stt.providers.funasr` command definition so it cannot take precedence.

```yaml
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

Restart the gateway or CLI and send a short voice note. If the provider
is missing, run `hermes plugins enable funasr-local` in that profile and
restart. If the service is unreachable, check its terminal and port.
The model picker works even when the server is stopped.

- For Cantonese, use `language: yue` or keep `auto` for mixed recordings.
  SenseVoice also accepts `zh`, `en`, `ja` and `ko`. The plugin maps `zh-HK`
  to `yue` for SenseVoice.
- Other choices are `fun-asr-nano`, `fun-asr-mlt-nano` and `paraformer`.
  Change both the server's `--model` and the profile's `model`. Language
  support varies by model. Use `auto` to omit the language hint.
- To switch back, restore your previous speech settings and run
  `hermes plugins disable funasr-local`. Stop the server separately.

## What leaves the plugin

The plugin checks Hermes read permission for the selected recording.
It checks `GET /health` and posts the audio with a generic filename,
the model, the JSON output format and an optional language hint to
`POST /v1/audio/transcriptions`. Both requests go only to
`http://127.0.0.1` on the configured port. Use a trusted local server.
The health check verifies the response shape and does not authenticate the
listener. The plugin ignores proxy environment settings and redirects.

The plugin runs no shell commands or background processes, stores no
credentials, sends no telemetry and does not update itself. The separate
server can use temporary files and cache model downloads. Hermes may send
the resulting text to the configured language model.

## Verification

Tested on Linux CPU with Hermes Agent 1.1.2, FunASR 1.5.0 and SenseVoiceSmall.
Seven recordings through the Hermes transcription dispatcher matched direct
server results, including Cantonese, Mandarin, English and silence across
WAV, OGG, M4A and WebM. One WebM clip had the same one-character recognition
error on both paths. Other models and external messaging accounts were not
tested. To run offline protocol checks from a FunASR checkout, use the
Hermes Python environment and run `python integrations/hermes/tests/test_local.py`.
