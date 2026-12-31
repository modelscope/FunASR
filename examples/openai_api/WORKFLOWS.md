# Low-code Workflow Recipes for the FunASR OpenAI-Compatible API

[中文](WORKFLOWS_zh.md)

Want to upload a recording and download the text? [Start with the n8n form](WORKFLOWS.md#n8n-http-request-node). It runs with the published FunASR package on CPU, without a repository checkout.

Has the speaker finished? [Compare two clips with Jev in n8n](WORKFLOWS.md#n8n-jev) without running a server.

[Transcribe a source in Open Notebook](WORKFLOWS.md#open-notebook) using SenseVoice on CPU, with a [Compose file](funasr-stt.yaml) for an existing notebook.

Use this guide when you want Dify, Langflow, n8n, webhook workers, or another workflow engine to call a private FunASR speech API. These are multipart HTTP recipes, not a compatibility guarantee for every workflow product or version.

The example server has **no built-in authentication or upload limit**. A client URL containing `localhost` does not restrict the server's listening address. Keep local checks on loopback; before sharing, configure TLS, gateway authentication, upload/time/rate limits, private health/model/schema access, and audio/transcript retention using the [security and gateway guide](SECURITY.md). A placeholder API key does not authenticate the server.

## Dify speech to text

For voice input in a Dify app, install the [official FunASR provider](https://marketplace.dify.ai/plugin/langgenius/funasr). It returns transcript text. If you need JSON fields such as `segments`, use the HTTP node further down this page.

1. Start [SenseVoice on CPU](../../docs/agent_integration.md#http-server). The [Dify setup guide](../dify/README.md) shows how to check the [5.5-second sample](../../web-pages/product-site/assets/audio/speech-sample.wav) before connecting Dify. Look for “欢迎大家来体验达摩院推出的语音识别模型”.
2. Under **Model Provider → FunASR**, set **Server URL** to `http://127.0.0.1:8000/v1` only if the plugin shares the server's network namespace. For Docker, use a protected private address reachable from the plugin. Leave **API Key** empty for the local test.
3. Select `sensevoice` for speech to text, enable voice input in the app and try a short recording. If it works, skip the example server setup below.

## AnythingLLM and Screenpipe

Use [SenseVoice on CPU](../../docs/agent_integration.md#http-server) to transcribe a recording locally. With the server dependencies installed, start it in a separate terminal.

```bash
funasr-server --host 127.0.0.1 --port 8000 --device cpu --model sensevoice
```

Choose **OpenAI Compatible** for transcription. Both clients need the same model but build the request URL differently.

| Client | Server address to enter | Model |
| --- | --- | --- |
| AnythingLLM | `http://127.0.0.1:8000/v1` | `sensevoice` |
| Screenpipe | `http://127.0.0.1:8000` | `sensevoice` |

- **AnythingLLM** — In transcription settings, set **Base URL** and **Transcription Model**. Replace the `whisper-small` placeholder. Upload the [sample WAV](../../web-pages/product-site/assets/audio/speech-sample.wav) as a document. Check the extracted text for “欢迎大家来体验达摩院推出的语音识别模型”. This covers audio imports. Meeting Assistant uses a separate path.
- **Screenpipe** keeps MP3 as the default. Select **Test and enable**. The test sends one second of silence, so an empty transcript is expected. Record a short phrase with consent and check the **Audio** panel on the timeline. Leave `/v1` out of the address because the client adds `/v1/audio/transcriptions`. Use **Send raw WAV audio (instead of MP3)** only if you want WAV.

Leave the key blank for this loopback test. If the collector runs in a container, its loopback points inside the container. Use a [protected endpoint](SECURITY.md) reachable from the collector. Your embedding or chat provider may still receive the transcript.

For a 404, check that the request path is exactly `/v1/audio/transcriptions`. For an unknown model, check `http://127.0.0.1:8000/v1/models` and copy a model ID.

## Open Notebook

Turn a recording into a searchable source in [Open Notebook](https://github.com/lfnovo/open-notebook). Keep your chat and embedding settings. The speech service runs SenseVoice on CPU. Your other providers may still receive the **transcript**.

**Already using Open Notebook with Docker Compose?** Download [funasr-stt.yaml](funasr-stt.yaml) next to your existing `docker-compose.yml`. On GitHub choose **Download raw file**. From that directory, use the same Compose project name as your running notebook.

```bash
docker compose -f docker-compose.yml -f funasr-stt.yaml up -d --build funasr-stt
docker compose -f docker-compose.yml -f funasr-stt.yaml ps funasr-stt
```

Wait for **healthy**. The first start downloads the model and voice detector into a reusable volume. To use Hugging Face, set `FUNASR_HUB=hf` before starting. The file requires Compose with `dockerfile_inline` support and the default project network. Only trusted containers should share it. The service has no authentication and publishes no host port.

**Running both apps directly on one computer?** Use the [HTTP server installation steps](../../docs/agent_integration.md#http-server), then start it with the command below. Port 8967 leaves port 8000 free for SurrealDB.

```bash
funasr-server --host 127.0.0.1 --port 8967 --device cpu --model sensevoice
```

1. In **Manage → Models**, add an **OpenAI Compatible** configuration named **FunASR**. Leave **API Key** empty. For **Base URL**, use `http://funasr-stt:8967/v1` in the Compose project or `http://127.0.0.1:8967/v1` when running both apps directly.
2. In **Discover Models**, choose **STT** and add `sensevoice`. Under **Default Model Assignments**, set **Speech-to-Text Model** to this entry. A successful connection test only checks the model list.
3. Download the [5.5-second Mandarin sample](../../web-pages/product-site/assets/audio/speech-sample.wav), add it as a file source and open the processed source. Look for “欢迎大家来体验达摩院推出的语音识别模型”. You can now add your own recording.

If the worker cannot connect, check the URL from the worker's network. In Docker, `127.0.0.1` points to the worker itself. End the base URL at `/v1`. The client appends `/audio/transcriptions`.

## Langflow

Use **FunASR Transcription** to turn a recording into text. Run Langflow and FunASR in separate Python environments on the same computer.

1. In one terminal, [start SenseVoice on CPU](../../docs/agent_integration.md#http-server) and leave it running. Download the [5.5-second Mandarin sample](../../web-pages/product-site/assets/audio/speech-sample.wav). On GitHub, choose **Download raw file**.
2. In another terminal, activate a fresh Python environment. Install Langflow and its [component bundle](https://pypi.org/project/lfx-bundles/) together so the installer selects compatible releases. These Bash commands allow access to loopback for a private, single-user test.

```bash
python -m pip install langflow lfx-bundles
LANGFLOW_SSRF_ALLOWED_HOSTS=127.0.0.1 langflow run --host 127.0.0.1 --port 7860
```

[Download the Langflow transcription flow](../langflow/funasr-langflow.json) and import `funasr-langflow.json` into [local Langflow](http://127.0.0.1:7860).
On GitHub, use **Download raw file**. Saving the web page produces HTML that Langflow cannot import.
The JSON includes the Python code for three components and their [MIT license](https://github.com/modelscope/FunASR/blob/main/examples/langflow/LICENSE). [Review the source](https://github.com/modelscope/FunASR/blob/main/examples/langflow/funasr-langflow.json) before importing.

1. In **FunASR Transcription → Audio File**, upload the sample. Keep **FunASR Base URL** at `http://127.0.0.1:8000/v1` and **Model** at `sensevoice`. Leave **API Key** blank for this local server.
2. Run **Chat Output**. Expect “欢迎大家来体验达摩院推出的语音识别模型”. Replace the sample to transcribe your own recording.

**Parser** passes the `text` or `error` field to **Chat Output**. Message storage is off in the example.
To build the flow manually, connect **Transcript** to **Parser**, set the template to `{text}{error}` and connect the result to **Chat Output**.

- Missing component? Run `python -m pip show lfx-bundles` in the environment that launches Langflow. Restart Langflow after installation.
- HTTP 404? Check that **FunASR Base URL** ends in `/v1`. For HTTP 400 with `Unknown model`, enter `sensevoice` instead of `SenseVoiceSmall`.
- The FunASR download includes an edited transcription component. If the server returns `{"text":""}` for silence, **Chat Output** stays blank. Older flows or a component added from the palette may show `missing a text transcript` instead. Import the updated file as a new flow and retry the sample.
- Only an `error` field? Run `curl -fsS http://127.0.0.1:8000/health` from the Langflow environment and check that `models_loaded` includes `sensevoice`. Loopback inside a container points to the container itself. On shared deployments, use a protected gateway and have the administrator add its specific host to the existing `LANGFLOW_SSRF_ALLOWED_HOSTS` list. Keep SSRF protection enabled.

## Server preflight

First prepare the checkout and environment in the [example README](README.md#quick-start). Its fixed source revision is not a dependency/model lock or proof of a clean installation. The commands below start in that checkout's root, with its `.venv` already prepared. If the server is already running, skip startup and proceed to the checks; do not start a second process on the same port.

```bash
cd examples/openai_api
source ../../.venv/bin/activate
python server.py --host 127.0.0.1 --model sensevoice --device cpu --port 8000
```

After preparing CUDA dependencies, replace the CPU command with `python server.py --host 127.0.0.1 --model sensevoice --device cuda --port 8000`. For the distinct packaged `funasr-server` route, use [Agent integration](../../docs/agent_integration.md); startup defaults, aliases and response fields differ from this example.

In a second terminal on the same host, enter the same checkout's `examples/openai_api` directory and activate the same environment. Wait for model loading, then check the local service:

```bash
source ../../.venv/bin/activate
export FUNASR_BASE_URL="http://127.0.0.1:8000"
curl -fsS "$FUNASR_BASE_URL/health"
curl -fsS "$FUNASR_BASE_URL/v1/models"
curl -fsS "$FUNASR_BASE_URL/openapi.json"
```

Health and schema checks do not establish acoustic correctness. For transcription, use an existing local audio file as `meeting.wav` below; the README's public Chinese smoke sample is not a multilingual accuracy benchmark.

If the workflow engine runs in Docker, `localhost` usually means the workflow container itself. A host-loopback server is not automatically reachable from that container. Deliberately configure a private gateway/container network, then replace `FUNASR_BASE_URL` and the worker's `FUNASR_URL` with the address reachable from the workflow runtime. Use real gateway credentials when required; the local curl/Python examples below do not add authentication headers. Do not solve connectivity by exposing an unauthenticated port publicly.

## Postman smoke test

Before configuring a low-code tool, you can import the [Postman collection](POSTMAN.md) and run health, model-list, and transcription requests from a GUI. For schema-driven imports, use the [OpenAPI spec](OPENAPI.md). Set `FUNASR_BASE_URL`, choose a local audio file for the multipart `file` field, and keep `MODEL_ALIAS=sensevoice` for the first test.

For offline multi-speaker meetings, first prepare the isolated third-party MOSS service in the [MOSS deployment guide](../../docs/moss_transcribe_diarize.md), including its GPU and file-duration limits. Then set `MODEL_ALIAS=moss-transcribe-diarize` and keep `response_format=verbose_json` to preserve available native anonymous speaker segments. Do not add external VAD or `spk=true`; recording-local labels are not verified identities or stable IDs across recordings. Changing a client alias alone does not prepare that service.

## Multipart HTTP request

Every workflow engine eventually needs to send this request shape:

- **Method:** `POST`
- **URL:** `http://<funasr-host>:8000/v1/audio/transcriptions`
- **Body type:** `multipart/form-data`
- **File field:** `file`
- **Text field:** `model=sensevoice`
- **Text field:** `response_format=verbose_json`
- **Timeout:** Set according to maximum audio duration, for example 300 seconds for long files.

Equivalent curl command:

```bash
curl -fsS "$FUNASR_BASE_URL/v1/audio/transcriptions" \
  -F file=@meeting.wav \
  -F model=sensevoice \
  -F response_format=verbose_json
```

Map `text` to the transcript. With `model=sensevoice`, `response_format=verbose_json` requests speech intervals from VAD. It does not enable diarization. Check the [client response contract](CLIENTS.md#response-formats) before mapping other fields.

- **Example `server.py`** converts `sentence_info` into `segments` or returns `segments=[]`. Map recording length to `duration` in seconds (0 if unavailable). If your workflow reads latency from an older example, switch to `inference_time` for the seconds spent in `generate()`. The response includes the resolved `model` alias and echoes the submitted `language` hint or `auto`.
- **Packaged `funasr-server`:** `duration` is audio length in seconds, with 0 possible if fallback audio metadata cannot be read. It can return coarse text-based segments, not forced alignment. Its verbose response includes `task` and segment `id`/`words`, but no top-level `model`; language can use backend detection. For non-native diarization models, `spk=true` opts into a separate speaker pipeline, subject to its model/dependencies. The example has no `spk` form field.

Segment `start`/`end` use seconds, not the SDK's millisecond coordinates. A `speaker` field can be absent, null, numeric or a string; labels do not identify a person. Neither nonempty segments nor `verbose_json` guarantees accurate subtitle alignment. HTTP display text strips SenseVoice rich tags; it is not the SDK raw-tag result or a dedicated emotion/event response. SDK fields/options such as `timestamp`, `timestamps`, `ctc_timestamps`, `use_itn`, hotwords and raw arrays are not additional form fields; raw SDK timestamps are not automatically converted into HTTP segments.

Example response for a 3.2-second recording with no `sentence_info`. Inference took 0.42 seconds.

```json
{"text": "recognized speech", "segments": [], "language": "auto", "duration": 3.2, "inference_time": 0.42, "model": "sensevoice"}
```

Illustrative packaged-server response for a 3.2-second file and a coarse fallback segment, without speaker opt-in. These examples describe schemas, not new model measurements:

```json
{
  "task": "transcribe",
  "language": "en",
  "duration": 3.2,
  "text": "recognized speech",
  "segments": [
    {"id": 0, "start": 0.0, "end": 3.2, "text": "recognized speech", "words": []}
  ]
}
```

## Dify custom tool or HTTP node

Use this pattern when a Dify application receives an uploaded audio file or a URL to internal audio storage.

### Direct file upload path

Configure an HTTP request node or custom tool with:

- Method: `POST`
- URL: `http://<funasr-host>:8000/v1/audio/transcriptions`
- Body: `multipart/form-data`
- File part: `file`, bound to the uploaded audio variable
- Text parts: `model=sensevoice`, `response_format=verbose_json`
- Output variable: map `text` as the transcript; inspect `segments` availability and provenance before using timestamps or speaker labels

### Audio URL path

Some workflow tools pass a file URL rather than raw multipart bytes. A URL string in the multipart `file` field is not an audio upload. Prefer direct binary uploads or controlled storage object IDs resolved by a reviewed storage client.

The following sketch is only for an operator-approved URL in trusted storage. Destination allowlists, private-network access policy, redirect validation, download byte limits and authentication are **not implemented**. `requests.get` follows redirects and buffers the entire response; its timeout is not a byte cap or a complete end-to-end deadline. Do not pass user-supplied URLs to this helper. Before accepting them, require a reviewed download boundary enforcing all those controls, including blocking unintended private/metadata destinations and checking each redirect. Being inside a trusted network is not an SSRF defense.

For this trusted-input illustration:

1. An operator supplies an approved audio URL and metadata to the worker.
2. The worker downloads the file from trusted storage.
3. The worker posts multipart data to FunASR.
4. The worker returns the service JSON; downstream nodes check optional fields. Logs must not expose signed URLs, credentials or private transcripts.

In the same activated client environment, install the separate HTTP dependency:

```bash
python -m pip install requests
```

Set `FUNASR_URL` for the prepared service; this default is for a worker on the same host. The function definitions can be imported by your worker, but do not create an HTTP listener or implement inbound authentication/upload limits.

```python
import requests

FUNASR_URL = "http://127.0.0.1:8000/v1/audio/transcriptions"

def transcribe_from_url(audio_url: str) -> dict:
    audio_response = requests.get(audio_url, timeout=120)
    audio_response.raise_for_status()
    files = {"file": ("audio.wav", audio_response.content, "audio/wav")}
    data = {"model": "sensevoice", "response_format": "verbose_json"}
    response = requests.post(FUNASR_URL, files=files, data=data, timeout=300)
    response.raise_for_status()
    return response.json()
```

Keep this illustration restricted to approved inputs; hostname validation alone is not a complete safe-download policy.

## n8n HTTP Request node

**[Download the n8n audio form](n8n-transcribe.json)** and the [5.5-second Mandarin sample](../../web-pages/product-site/assets/audio/speech-sample.wav). On GitHub file pages, choose **Download raw file**. The template uses four built-in nodes, contains no credentials and starts inactive.

1. **Start SenseVoice.** Follow the [packaged HTTP server instructions](../../docs/agent_integration.md#http-server) for CPU and leave the terminal running. If the SenseVoice example above is already running, use it and skip this step.
2. **Import the JSON.** In a new workflow on a private, self-hosted n8n instance, import from file. Check the URL in **Transcribe with FunASR**. The default `127.0.0.1:8000` assumes n8n and the server share a network namespace. In Docker, use a protected private address reachable from the worker.
3. **Check workflow settings.** Importing can leave instance defaults in place. Disable saving manual, successful and failed executions. If **Execution Logic** is available, select **v1**. Save and verify the settings.
4. **Test the download.** Select **Execute Workflow**, open the test form and upload the sample. The UTF-8 file `transcript.txt` should contain “欢迎大家来体验达摩院推出的语音识别模型”. To send the text to another app, connect it directly after **Transcribe with FunASR** and read `{{$json.text}}`.

The form has no login. Use non-sensitive audio on a private test instance. Before publishing a form, protect both endpoints, limit uploads and review [execution data and retention](SECURITY.md).

Recommended HTTP Request settings:

- **Method:** `POST`
- **URL:** `http://<funasr-host>:8000/v1/audio/transcriptions`
- **Send Body:** enabled
- **Body Content Type:** `Form-Data` / multipart
- **Binary file field:** `file`
- **Additional form fields:** `model=sensevoice`, `response_format=verbose_json`
- **Response Format:** JSON
- **Timeout:** Increase for long recordings.

After the request, use `{{$json.text}}` as the transcript. Route `{{$json.segments}}` onward only after checking it exists and is useful for the task; empty or coarse segments must not be treated as verified subtitle timing or diarization. Node labels and binary-property configuration vary with the installed n8n version; `file` is the outgoing multipart field, not necessarily the name of the incoming binary property.

### n8n OpenAI Audio node

For OpenAI Audio > Transcribe node versions that send `model=whisper-1`, FunASR maps that compatibility alias to the model selected at server startup; it does not select a Whisper checkpoint. Set Base URL to your reachable service URL with `/v1`. A non-empty placeholder key is only for an unprotected local endpoint; supply real credentials for an authenticated gateway. Verify the installed node version's request behavior rather than assuming all versions match. Use this recipe for plain transcription; use the HTTP Request node for explicit `response_format` and any supported speaker opt-in, still subject to the response limits above.

## n8n Jev

[Listen to A and B](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=en). Both clips end with an extra 512 ms of silence. Which speaker sounds finished?

1. [Download the n8n workflow](../../web-pages/product-site/assets/workflows/n8n-turn.json). In a new workflow, choose **Import from File** and select the JSON.
2. Review **Public clips** and both HTTP Request nodes. Choose **Execute workflow**. The workflow sends the two public WAV links to the [Jev-Tiny Space](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion). It needs no API key or local model.
3. Open **Keep listening** and **Reply**. We saw a probability of 0.186 for A and 0.998 for B. With a threshold of 0.5, only B reached **Reply**. Both branches display results without sending a message.

The hosted queue is for recorded examples. Keep private audio and signed links out of it. If the Space is asleep, open it and wait until it is ready before trying again. Incomplete results stop the workflow.

[View the workflow source](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/3d3fedf626698209f5d5ad5f151ef498c5b0ca28/examples/tasks/turn_completion/n8n-turn.json) · [Qwen-Audio-Jev](https://github.com/QwenAudio/Qwen-Audio-Jev) · [Local turn detection](../../docs/agent_integration.md#livekit-agents). Tiny weights use CC BY-NC-SA 4.0 for non-commercial use.

## Webhook worker pattern

Use this when the workflow engine cannot send multipart files reliably or when audio needs pre-processing. This POSIX temporary-file example uses the same `requests` dependency and closes the upload handle. It accepts bytes already held in memory: apply upload limits before buffering them. It is a function, not a protected webhook server.

```python
from pathlib import Path
import tempfile
import requests

FUNASR_URL = "http://127.0.0.1:8000/v1/audio/transcriptions"

def transcribe_bytes(filename: str, payload: bytes, content_type: str = "audio/wav") -> dict:
    with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix or ".wav") as tmp:
        tmp.write(payload)
        tmp.flush()
        with open(tmp.name, "rb") as audio:
            response = requests.post(
                FUNASR_URL,
                files={"file": (filename, audio, content_type)},
                data={"model": "sensevoice", "response_format": "verbose_json"},
                timeout=300,
            )
    response.raise_for_status()
    return response.json()
```

Audio conversion, file-size checks, request IDs, inbound/upstream authentication and retry policy are not implemented here. Enforce them at the appropriate boundary before shared use; retries can repeat expensive transcription work.

## Production guardrails

- Put authentication, TLS, upload-size limits, and rate limits in front of FunASR before sharing it across teams; use the [security and gateway guide](SECURITY.md) for proxy and gateway patterns.
- Use `/health` for workflow readiness checks and `/v1/models` to validate model aliases.
- Log request id, audio duration, model alias, response format, device, latency, and error type.
- Set workflow timeouts according to maximum audio duration; split very long recordings before sending them through low-code tools.
- Keep private audio in trusted storage and avoid putting signed URLs, credentials, or transcripts into public logs.
- Run the same workflow with at least one public smoke sample and one realistic private sample before production use.

## Troubleshooting

- **Workflow can call `/health` but transcription fails:** Confirm the request is `multipart/form-data` and the binary field is named `file`.
- **`localhost` connection fails from Dify or n8n:** Use the host, Compose service, or Kubernetes service reachable from the workflow runtime.
- **Response has no usable `segments`:** Request `response_format=verbose_json` and check the deployed model. Silence or missing `sentence_info` can yield an empty list. Speaker labels depend on the model and configuration.
- **Requests time out:** Increase HTTP timeout or split long recordings.
- **First request is slow:** Preload the model with `--model sensevoice` and use `/health` as a readiness check.
- **Unknown model alias:** Call `/v1/models` and use one of the returned aliases.
