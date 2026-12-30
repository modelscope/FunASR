# Transcribe speech in Dify with FunASR

[中文](README_zh.md) · [Install the official Dify plugin](https://marketplace.dify.ai/plugin/langgenius/funasr) · [Download a 5.5-second Mandarin sample](../../web-pages/product-site/assets/audio/speech-sample.wav)

Use Dify's **FunASR** speech-to-text provider to send a recording to your own recognizer and get text back. Start with SenseVoice on CPU. If you already run the server, skip to [Connect Dify](#connect-dify).

## Start SenseVoice on CPU

In a fresh Python environment, run the following commands. Skip the first line if your installed PyTorch and torchaudio already work together.

```bash
python -m pip install torch torchaudio
python -m pip install funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --device cpu --model sensevoice --port 8000
```

The first run downloads SenseVoice and the voice activity detector. Leave this terminal open. The server listens only on this machine.

## Check the transcript

Download the [sample WAV](../../web-pages/product-site/assets/audio/speech-sample.wav) using **Download raw file** on GitHub. In a second terminal, run this command from the download directory.

```bash
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@speech-sample.wav -F model=sensevoice
```

Look for **欢迎大家来体验达摩院推出的语音识别模型** in the JSON `text` field. A successful health check alone doesn't test transcription.

## Connect Dify

1. Install [FunASR by langgenius](https://marketplace.dify.ai/plugin/langgenius/funasr) in your Dify workspace. In **Settings → Model Provider**, configure **FunASR**.
2. Set **Server URL** to the base address the plugin can reach. Use `http://127.0.0.1:8000/v1` only when the plugin and server share the same network namespace. The plugin appends `/audio/transcriptions`.
3. Leave **API Key** empty for this loopback test. If a gateway requires authentication, use its key. Select `sensevoice` as the speech-to-text model and enable speech input in your app.
4. Use a short, non-sensitive recording and check the text in your app. The plugin's predefined models accept files up to 25 MB. Dify or your gateway may set a smaller limit.

**Using Docker?** Loopback inside a container points to that container. A separate server listening on a shared private network under the service name `funasr` can use `http://funasr:8000/v1`. The loopback command above cannot serve a separate container. Protect network access with [TLS, authentication and upload limits](../openai_api/SECURITY.md). Review how Dify and downstream tools store or forward transcripts.

## Choose another route

- **Another model.** Match the server and Dify preset. The packaged server also supports `paraformer` and `fun-asr-nano`. See the [server guide](../../docs/agent_integration.md#http-server) for model and device requirements. For English audio, select `paraformer-en` if the server lists it at `/v1/models`. On an older package without that preset, use the [example server](../openai_api/README.md#api-contract).
- **File upload in a workflow.** To read JSON fields such as `segments`, use a [multipart HTTP node](../openai_api/WORKFLOWS.md#dify-custom-tool-or-http-node). The [speech-to-text provider](https://github.com/langgenius/dify-official-plugins/tree/main/models/funasr) returns transcript text. Available timing and speaker data depend on the model and request.

[FunASR](https://github.com/modelscope/FunASR) · [Dify](https://github.com/langgenius/dify) · [FunASR website](https://www.funasr.com)
