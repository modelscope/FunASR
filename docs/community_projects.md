[English](./community_projects.md) | [简体中文](./community_projects_zh.md)

# FunASR Community Integrations

[Export Nano captions from Xinference](#xinference), [create SRT files or live captions with WhisperLiveKit](#whisperlivekit), [edit video captions with AutoClip](#autoclip), convert [recordings to Markdown](#markitdown), [translate a recording with Luna Translator](#luna-translator), [dictate in textgen](#textgen), [connect RAGFlow](#ragflow), [talk to an OpenMAIC classroom](#openmaic), use [SpeechRecognition](#speechrecognition), [transcribe a WAV with Voxtype](#voxtype) or browse [projects with upstream integrations](#speech-to-speech). We check upstream entries against each project's default branch and link merged changes where available. Each project controls its releases, hardware support and API stability.

## MarkItDown

**Turn a recording into Markdown with timestamps.** Use the [FunASR plugin for Microsoft MarkItDown](https://github.com/modelscope/FunASR/tree/main/examples/markitdown) in a fresh Python 3.10+ environment. Save [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) in the working directory.

```bash
python -m pip install https://www.funasr.com/assets/downloads/markitdown-funasr.zip
markitdown --list-plugins
markitdown --use-plugins speech-sample.wav -o notes.md
```

Check that `funasr` is listed before enabling plugins. Open `notes.md` to read the transcript. **00:00** marks the first speech segment in this sample. Replace the filename with a WAV, MP3, M4A, MP4 or FLAC recording up to 30 minutes long. SenseVoice detects Mandarin, Cantonese, English, Japanese and Korean on CPU.

The first run downloads SenseVoiceSmall and FSMN-VAD unless cached. For offline use, set `FUNASR_MARKITDOWN_MODEL` and `FUNASR_MARKITDOWN_VAD` to the respective local model directories. The CLI enables all installed plugins. For private recordings, use the [isolated Python example](https://github.com/modelscope/FunASR/tree/main/examples/markitdown#local-files-only) with built-in converters disabled.

## Luna Translator

**Turn a short Mandarin recording into English captions.** Download the [Luna Translator Community v0.4.0 source](https://github.com/VUILabsAI/Luna-Translator/releases/tag/v0.4.0) and this [5.5-second WAV](../web-pages/product-site/assets/audio/speech-sample.wav). SenseVoice transcribes speech on the CPU. A separate local model translates the text. Captions work without a speech synthesizer or a cloud API key.

**1. Start transcription.** Run the following commands in a fresh Python virtual environment. The first run downloads SenseVoiceSmall and FSMN-VAD. Leave this terminal running.

```bash
python -m pip install torch torchaudio
python -m pip install funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --port 8000 --model sensevoice --device cpu
```

**2. Connect a translation model.** Start a chat service on the same machine that streams completions over SSE. This example assumes Ollama is serving `qwen2.5:3b`. For a different local server, change `LOCAL_LLM_URL` and `LOCAL_LLM_MODEL`. With Go and Node.js installed, open another terminal at the Luna repository root and start the relay. Restrict port 8080 to trusted devices.

```bash
export DEMO_MODE=false DATA_DIR="$HOME/.luna-local"
export LOCAL_STT_URL=http://127.0.0.1:8000/v1/audio/transcriptions
export LOCAL_STT_MODEL=sensevoice
export LOCAL_LLM_URL=http://127.0.0.1:11434/v1/chat/completions
export LOCAL_LLM_MODEL=qwen2.5:3b
go -C backend run .
```

**3. Try the recording.** Open another terminal at the Luna repository root.

```bash
npm ci
npm run dev --workspace web -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173` and sign in with the password in `$HOME/.luna-local/admin-password`. Check that the page identifies a local or LAN model. Set Chinese to English. You can decline microphone access for this file test. Under **Audio input**, click **Choose WAV**, select the downloaded recording and click **Quick start**. Review the consent prompt before continuing.

Look for a source caption beginning with “欢迎大家来体验” followed by the English translation. Check names against the audio. On one run the recognizer wrote “打摩院” for “达摩院”. If only the Chinese caption appears, check the translation model name and streaming support. Luna submits each segment at a pause or a duration limit. See [Luna's local interpreting settings](https://github.com/VUILabsAI/Luna-Translator/blob/v0.4.0/docs/providers.en.md).

**4. Save bilingual subtitles.** Wait for playback to finish and the translation to appear. Click **Back**, then **More settings** → **View history**. Open the latest **Interpreting session**. **Subtitle content** defaults to the translation alone. Select **Both (original on top)** and download the `.srt` or `.vtt` file. Open it and check that a single time range contains the Mandarin line above the English translation.

## textgen

**Dictate into a chat draft.** The [FunASR STT extension](https://github.com/zhifu-gao/funasr_stt) runs SenseVoiceSmall on the machine hosting [textgen](https://github.com/oobabooga/textgen#installation). Start with the full installation, Git and FFmpeg. Stop the server, activate textgen’s Python environment and run these commands from the directory containing `server.py`. Leave other microphone extensions disabled.

```bash
git clone https://github.com/zhifu-gao/funasr_stt.git extensions/funasr_stt
python -m pip install -r extensions/funasr_stt/requirements.txt
python server.py --extensions funasr_stt
```

In **FunASR STT → Settings**, clear **Send automatically when the chat box is empty** to review your words first. Type a short note, click **Rec.**, speak and click **Stop**. Allow microphone access when prompted. The first recording may take longer while the model downloads. Your note should remain above the transcript. Check both lines before sending.

If **Rec.** is missing, look for `funasr_stt` under **Session → Available extensions**. If it is absent, check that `extensions/funasr_stt/script.py` exists in the directory you launched from and restart textgen.

## RAGFlow

**Use local speech recognition for audio files in RAGFlow.** For a CPU trial on the same host, start the server in a fresh Python environment. The first run downloads SenseVoiceSmall and FSMN-VAD.

```bash
python -m pip install funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --port 8000 --model sensevoice --device cpu
```

Save [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) in your working directory. From a second terminal, check that the response contains a nonempty `text` field.

```bash
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions -F model=sensevoice -F file=@speech-sample.wav
```

1. In RAGFlow, choose the **FunASR** provider. Use `http://127.0.0.1:8000/v1` as the base URL. The [provider](https://github.com/infiniflow/ragflow/blob/v1.1.0/internal/entity/models/funasr.go) appends the transcription path.
2. Choose **ASR** and enter `sensevoice` for the model ID. If an added model appears under **Chat** in v1.1.0, hover over its type badge and click the pencil. Clear **Chat**, select only **ASR** and save. [RAGFlow #24464](https://github.com/infiniflow/ragflow/pull/24464) fixes type detection on refresh in later builds.
3. If the [catalog](https://github.com/infiniflow/ragflow/blob/v1.1.0/conf/models/funasr.json) sends `SenseVoiceSmall` and the server rejects that name with HTTP 400, use the **…** menu by the model list to add a custom model named `sensevoice`, type **ASR**. Existing names are read-only. Test the same WAV before importing a collection.

**Import a phone recording.** Builds with [RAGFlow #24521](https://github.com/infiniflow/ragflow/pull/24521) accept M4A files in datasets. If your build skips them, use FFmpeg to make a mono WAV locally and upload the WAV. The command leaves the recording intact and stops if the output file already exists.

```bash
ffmpeg -n -i "Voice Memo.m4a" -vn -ac 1 -ar 16000 -c:a pcm_s16le "Voice Memo.wav"
```

For a quick check, upload `speech-sample.wav` to a test dataset and run parsing. Open the extracted text and look for `语音识别` (speech recognition). If the server returned text but the dataset is empty, check the worker's connection to the server and the dataset's ASR model before changing the audio.

**Docker:** Inside a container, `127.0.0.1` points to that container. Use a server address reachable from the RAGFlow worker, such as `http://funasr:8000/v1` for a service named `funasr` listening on the same private network. Keep its unauthenticated port off the public internet.

## OpenMAIC

**Use your microphone in a self-hosted [OpenMAIC classroom](https://github.com/THU-MAIC/OpenMAIC/releases/latest).** Run SenseVoiceSmall on the same computer as OpenMAIC. Speech recognition needs no API key. Configure the classroom language model separately.

```bash
python -m pip install funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --port 8000 --model sensevoice --device cpu
```

OpenMAIC reads [openmaic.yml](https://github.com/THU-MAIC/OpenMAIC/blob/v1.8.1/packages/docs/content/docs/configuration.mdx) from its launch directory. Setting `ASR_FUNASR_BASE_URL` alone does not enable speech input.

[Download the voice configuration](../examples/openai_api/openmaic.yml). If you already have this file, merge the two entries below to keep the rest of your classroom settings.

```yaml
providers:
  localasr:
    preset: funasr-asr
    baseUrl: http://127.0.0.1:8000/v1
slots:
  asr: localasr:sensevoice
```

Restart OpenMAIC. Open the classroom on localhost or HTTPS and allow microphone access.

1. Open **Settings → Models and services → Individual setup**. In the **Voice** row, click the current selection or **Set up**. The row may show a text-to-speech voice.
2. Switch to **Speech recognition → Manage providers**. Under **Added**, click **Edit** next to `localasr`.
3. Under **Try it out**, click **Start Recording**, say a short sentence, then click **Stop Recording**. Check the text field for your words.

If the row is locked, ask the workspace administrator to check the configuration. If `localasr` is missing, check that you restarted OpenMAIC from the directory containing `openmaic.yml`.

In the earlier interface, open **Settings → Model Services → Speech Recognition**, select **FunASR (Local) · localasr** and record under **Test ASR**.

Set the local address in the server configuration. The workspace provider form rejects loopback addresses. If OpenMAIC runs in a separate container, replace `127.0.0.1` with an address the container can reach on a private network.

## SpeechRecognition

**Transcribe a WAV file on CPU** with the [optional plugin maintained by FunASR](https://github.com/modelscope/FunASR/tree/main/examples/speech_recognition). It uses SpeechRecognition's experimental plugin API and installs separately. Start in a fresh Python 3.10+ virtual environment.

```bash
python -m pip install https://www.funasr.com/assets/downloads/funasr-speechrecognition.zip
```

Save [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) in the working directory. Call `load_recognizer_plugins()` once at startup. It loads all installed SpeechRecognition plugins, so use an environment where you trust each one.

```python
import speech_recognition as sr
from speech_recognition.experimental.plugins import load_recognizer_plugins

load_recognizer_plugins()
r = sr.Recognizer()
with sr.AudioFile("speech-sample.wav") as source:
    audio = r.record(source)
print(r.recognize_funasr(audio, language="auto"))
```

The first run downloads `iic/SenseVoiceSmall` from ModelScope unless cached. To use local weights, add `model="/path/to/SenseVoiceSmall"` to `recognize_funasr()`. To transcribe your own WAV, change the path in `sr.AudioFile()`.

<a id="speech-to-speech"></a>
## Hugging Face speech-to-speech: SenseVoice
The [PyPI release](https://pypi.org/project/speech-to-speech/) includes the [native SenseVoiceSmall backend](https://github.com/huggingface/speech-to-speech/pull/319).
Use a separate Python 3.11+ environment. Install the `sensevoice` extra and select `sense-voice` at runtime.

```bash
python -m pip install "speech-to-speech[sensevoice]"
speech-to-speech serve --stt sense-voice \
  --sense_voice_stt_device cpu \
  --sense_voice_stt_model_name FunAudioLLM/SenseVoiceSmall \
  --sense_voice_stt_language zh --help
```

The `--help` command only checks the options. To test CPU recognition before setting up
an LLM or TTS, save the [standalone example](https://github.com/modelscope/FunASR/blob/main/examples/speech_to_speech/transcribe.py) (**Download raw file**) and the
[Mandarin sample](../web-pages/product-site/assets/audio/speech-sample.wav) in the same directory. Run this in your terminal.

```bash
python transcribe.py speech-sample.wav --language zh
```

Expect “欢迎大家来体验达摩院推出的语音识别模型。” The first run downloads the checkpoint.
For a complete local copy, append `--model /path/to/SenseVoiceSmall`.
For your own recordings, use a 16 kHz mono PCM16 WAV. Language choices are
`auto`, `zh`, `yue`, `en`, `ja` and `ko`.

Follow the [upstream guide](https://github.com/huggingface/speech-to-speech) to configure the other stages, then remove `--help` to start the service.
The CPU option here only selects the STT device. LLM and TTS backends may need separate credentials or network access.
Review `--log_transcripts` and the upstream logging settings before processing private recordings.
The standalone example prints the text. Speech segments can produce multiple interim results, so use the completion event for the final text.

## Xinference

**Turn a recording into timed subtitles.** If you already run Xinference locally, try the Nano realtime endpoint. As the recording plays, a short preview can change when the model hears the next word. The script waits for the final transcript and writes each sentence once, keeping revisions out of your SRT file.

**Launch the model.** Skip this step if you already have a realtime instance. This command uses the worker’s existing PyTorch environment. Check that it can load Fun-ASR-Nano and import `DynamicStreamingVAD` from `funasr.models.fsmn_vad_streaming.dynamic_vad`. The first launch may download model files.

```bash
xinference launch --model-type audio --model-name Fun-ASR-Nano-2512 --model-uid nano --disable-virtual-env --realtime true
```

**Export the captions.** Download [xinference_srt.py](../web-pages/product-site/assets/workflows/xinference_srt.py) and [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) into an empty folder. Open a terminal there with Python 3.11 or later. Replace `nano` with the UID of your running instance. Redirection overwrites an existing file of the same name.

```bash
python -m pip install "websockets>=15"
python xinference_srt.py speech-sample.wav --model-uid nano > speech.srt
```

Open `speech.srt` and check the cue number, time range and text. This sample produced the following cue on MLT-Nano. Segmentation, punctuation and timing can vary by model.

```text
1
00:00:00,610 --> 00:00:05,546
欢迎大家来体验达摩院推出的语音识别模型。
```

- **Choose a model.** On [Xinference v5.2.0](https://github.com/xorbitsai/inference/releases/tag/v5.2.0), use the Nano command above. For multilingual realtime transcription, use a build that includes [#7035](https://github.com/xorbitsai/inference/pull/7035), change the model name to `Fun-ASR-MLT-Nano-2512` and use the same new UID, such as `mlt`, in both commands.
- **Try your own audio.** Use a 16 kHz mono PCM16 WAV. Silence can produce an empty file on success. If the command fails, check the server address, instance UID and `--realtime true`. The script uses `http://127.0.0.1:9997` by default. For remote servers, pass a trusted HTTPS URL with `--endpoint`. If authentication is required, supply the key through the `XINFERENCE_API_KEY` environment variable.

## WhisperLiveKit

**Create an SRT file with SenseVoiceSmall.** Save [the sample recording](../web-pages/product-site/assets/audio/speech-sample.wav) as `speech-sample.wav` and open a terminal in its folder. You can transcribe a file without a microphone or a running server.

Activate a fresh Python 3.11–3.13 environment with FFmpeg on your path. [WhisperLiveKit 0.2.30](https://pypi.org/project/whisperlivekit/0.2.30/) installs FunASR 1.4.x with its `funasr` extra. We tested on Linux with a CPU. On Linux or Windows, you can install the CPU builds of PyTorch and TorchAudio together. On macOS, skip this CPU index.

```bash
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Install WhisperLiveKit and transcribe the sample. The first run downloads the model.

```bash
python -m pip install "whisperlivekit[funasr]>=0.2.30"
wlk transcribe --backend funasr --language auto --format srt speech-sample.wav -o sample.srt
```

Open `sample.srt` and look for a timestamp and “语音识别模型”. Check names before sharing. For your own recording, replace `speech-sample.wav` with its path and choose a new output filename.

**Optional live captions.** Run this command in the same environment.

```bash
wlk --backend funasr --language auto --host 127.0.0.1
```

Open `http://127.0.0.1:8000`, click the record button and allow microphone access. Say a sentence and pause to see the captions. Press Ctrl+C to stop the server. The [SenseVoice backend](https://github.com/QuentinFuxa/WhisperLiveKit/pull/385) detects Mandarin, Cantonese, English, Japanese and Korean. In 0.2.30, some English recordings can interrupt the live connection (1011). If that happens, save the recording and use the file command above.

## AutoClip

**Check captions in your browser.** This [nine-second video](https://funaudiollm-sensevoice-web.static.hf.space/example/chapters.mp4) has two [precomputed captions](../web-pages/product-site/assets/workflows/chapters.srt) from [AutoClip’s local SenseVoice integration](https://github.com/zhouxiaoka/autoclip/pull/244). You can edit them without installing AutoClip or downloading a model.

1. Save the video and `chapters.srt`. In the [SenseVoice Web editor](https://funaudiollm-sensevoice-web.static.hf.space/?demo=edit), select **Open subtitles**, then **Add media** to load the MP4. Both files stay in the browser.
2. Play the second caption at 3.16 seconds. Select **Edit text** and press Enter after “结束，” to wrap the line without changing its timing. Select **Apply edits** and **Save SRT**.

**Generate captions for your own clips.** These steps were checked against [AutoClip Desktop v1.8.4](https://github.com/zhouxiaoka/autoclip/releases/tag/v1.8.4).

1. Set up **Highlight analysis** first. Choose a running local model in Ollama or LM Studio if you want to keep the transcript off cloud services.
2. In **Settings → Providers & models**, search for `SenseVoice`. Select **Use SenseVoice** if shown, then **Prepare model**. Allow an internet connection and at least 8 GB of free disk space for setup. When **Model ready** appears, save the settings. Check that **Speech to subtitles** uses **SenseVoice on this device**.
3. Drag a video with speech onto the home screen. Skip attaching subtitles so AutoClip transcribes the audio. The built-in example already has subtitles. Choose a platform and select **Generate videos**.
4. In the finished clip card, open the arrow beside **Download** and choose **Download subtitles (.srt)**. This SRT follows the **edited clip**. The two captions above follow the original video.

## bili2text

**Transcribe a local video on CPU.** Download the `.whl` from [bili2text v0.4.2](https://github.com/lanbinleo/bili2text/releases/tag/v0.4.2) into a new folder. In that folder, use Linux Bash with uv, curl and FFmpeg on PATH. If you pick a later release, use its wheel filename. All four model files, including the tokenizer, come from [one ONNX repository](https://modelscope.cn/models/iic/SenseVoiceSmall-onnx).

```bash
uv venv --python 3.12
. .venv/bin/activate
uv pip install --torch-backend cpu "./bili2text-0.4.2-py3-none-any.whl[sensevoice]"
mkdir -p sensevoice
for f in model_quant.onnx am.mvn config.yaml chn_jpn_yue_eng_ko_spectok.bpe.model; do
  curl -fL --retry 3 "https://www.modelscope.cn/models/iic/SenseVoiceSmall-onnx/resolve/master/$f" -o "sensevoice/$f" || exit 1
done
curl -fL https://raw.githubusercontent.com/QwenAudio/SenseVoice/main/web/example/chapters.mp4 -o sample.mp4
bili2text tx sample.mp4 --provider sensevoice --model ./sensevoice </dev/null
cat .b2t/transcripts/original/*.txt
```

The sample produced “这并不是告别，这是一个篇章的结束，也是新篇章的开始。” in our CPU run. For your own video, repeat the `bili2text tx` command with its path. `--model` takes the **directory** containing all four files. Redirecting stdin skips interactive setup for this run. Find each result under `.b2t/transcripts/original/`.

## Voxtype

**Transcribe a WAV locally without Python.** Install [Voxtype 2.0](https://github.com/peteonrails/voxtype/releases/tag/v2.0.0) and save [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) in the current directory. Run these commands in Bash. The first download needs internet access. Your default model stays unchanged.

```bash
model=SenseVoiceSmall-Q8_0.gguf
voxtype setup --download --model "$model"
voxtype --model "$model" --gguf-backend cpu transcribe --plain speech-sample.wav
```

On Linux x86-64, the sample printed “欢迎大家来体验达摩院推出的语音识别模型”. Replace the filename with your own WAV. SenseVoice supports Mandarin, Cantonese, English, Japanese and Korean. To try Paraformer for Mandarin and English, change the first line to `model=paraformer-zh-Q8_0.gguf` and rerun the block.

**Upgrading from 1.x?** Voxtype 2.0 uses GGUF for both models. Run `voxtype setup migrate` to migrate an older ONNX configuration. An existing `[inference] device` setting takes precedence over `--gguf-backend`.

## Handy

[Handy v0.10.3](https://github.com/cjpais/Handy/releases/tag/v0.10.3) is an independently maintained dictation app for Windows, macOS and Linux. Speech recognition runs locally without Python, a server or an API key.

1. Choose the languages you speak. Under **Choose a speech model**, click **Show all … models**. If Handy is already set up, search in **Models**.
2. Download one model. Try [Fun-ASR Nano](https://github.com/cjpais/Handy/blob/v0.10.3/src-tauri/src/catalog/catalog.json#L999-L1030) for Mandarin, English or Japanese. Choose [Fun-ASR Nano Multilingual](https://github.com/cjpais/Handy/blob/v0.10.3/src-tauri/src/catalog/catalog.json#L741-L800) for Arabic, Cantonese or Korean. Each is about 850 MiB. For a smaller download, [SenseVoice Small](https://github.com/cjpais/Handy/blob/v0.10.3/src-tauri/src/catalog/catalog.json#L1365-L1397) covers these languages except Arabic in about 241 MiB.
3. Finish setup and click in a blank note. Hold the shortcut Handy shows, speak and release. In toggle mode, tap once to start and again to stop. If the text doesn't appear, copy it from **History**.
4. To try a file, select English and save [this seven-second MP3](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512/resolve/master/example/en.mp3). Open **History → Transcribe File**, select the MP3 and look for “pieces of gold” near the end.

If you see [unsupported language (status 10)](https://github.com/handy-computer/transcribe.cpp/issues/339#issuecomment-8124808768), check the selected model's language list. For example, MLT-Nano can sometimes transcribe Spanish with the hint unset, but rejects `es`. For an explicit Spanish hint, choose **Whisper Small** and select **Spanish**.

Leave **Post Process** off to avoid sending text to a remote rewriting service. Handy keeps local copies of audio and text in **History**, where you can delete them.

The three default Q8_0 models were tested on CPU with Handy's [transcribe.cpp 0.6.0 engine](https://github.com/cjpais/Handy/blob/v0.10.3/src-tauri/Cargo.lock#L7344-L7368). The desktop steps were checked against the release source. Keyboard shortcuts and pasting were not tested.

## VoiceInk

If you already use [VoiceInk v2.31](https://github.com/Beingpax/VoiceInk/releases/tag/v2.31) on [macOS 15 or later](https://github.com/Beingpax/VoiceInk/blob/v2.31/README.md#requirements), you can run [SenseVoice Small](https://github.com/QwenAudio/SenseVoice) without Python or a separate server.

1. In **AI Models → Local**, choose [SenseVoice Small](https://github.com/Beingpax/VoiceInk/blob/v2.31/VoiceInk/Features/ModelLibrary/State/ModelCatalog.swift#L104-L110) and click **Download**. Wait for the model to finish downloading (about 253 MB).
2. In **Modes → New Mode**, name the mode and set **Transcription → Model** to SenseVoice Small. Turn off **AI Enhancement** to see the original transcript. Save and enable the mode.
3. Save the [seven-second English sample](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512/resolve/master/example/en.mp3). Open **Transcribe → Choose Files**, select the recording, choose the mode you saved and click **Start**. Listen for “50 pieces of gold” and check that phrase in the transcript.

The steps follow the interface in the release source. We tested [the same weights](https://github.com/Beingpax/VoiceInk/blob/v2.31/VoiceInk/Infrastructure/Providers/Transcription/TranscribeCpp/TranscribeCppModelCatalog.swift#L142-L152) on a Linux CPU with Mandarin, Cantonese, English, Japanese and Korean clips. We have yet to test the macOS app itself.

## CapsWriter-Offline

On Windows 10 or later (x64), use this independently maintained app to make subtitles locally with Fun-ASR-Nano.

1. Download the full [CapsWriter-Offline v2.6 ZIP](https://github.com/HaujetZhao/CapsWriter-Offline/releases/tag/v2.6). The Client package omits the server. Install the [VC++ runtime and FFmpeg](https://github.com/HaujetZhao/CapsWriter-Offline/blob/v2.6/docs/环境依赖安装说明.md) and put `ffmpeg` on your `PATH`.
2. Get `Fun-ASR-Nano-GGUF.zip` from [Models](https://github.com/HaujetZhao/CapsWriter-Offline/releases/tag/models). Extract it so the two ONNX files, GGUF decoder and `tokens.txt` sit in [`models/Fun-ASR-Nano/Fun-ASR-Nano-GGUF/`](https://github.com/HaujetZhao/CapsWriter-Offline/blob/v2.6/config_server.py#L69-L74).
3. In [`config_server.py`](https://github.com/HaujetZhao/CapsWriter-Offline/blob/v2.6/config_server.py#L12-L17), change `ServerConfig.model_type` from `'qwen_asr'` to `'fun_asr_nano'`. For local use, set `ServerConfig.addr` to `'127.0.0.1'` and disable optional text rewriting with `llm_enabled = False` in [`config_client.py`](https://github.com/HaujetZhao/CapsWriter-Offline/blob/v2.6/config_client.py#L61).
4. Copy a clip to an empty folder to avoid overwriting existing files. Start `start_server.exe`, then [drag the clip onto the `start_client.exe` icon](https://github.com/HaujetZhao/CapsWriter-Offline/blob/v2.6/docs/文件转录功能如何使用.md#L13-L34). By default, `talk.mp4` produces `talk.srt`, `talk.txt` and `talk.json` beside the video.

## Voice agents and applications

| Project | What is integrated | Start here |
|---|---|---|
| [recording-inbox](https://github.com/chenmozhe008/recording-inbox) | A self-hosted Feishu/Lark recording inbox that runs SenseVoiceSmall locally on macOS or Windows, then publishes structured meeting minutes and a timestamped transcript back to Feishu. The resumable pipeline has been exercised on multi-hour recordings, with a real CPU-only inference check and cross-platform mocked CI. | [Project guide](https://chenmozhe008.github.io/recording-inbox/), [macOS setup](https://github.com/chenmozhe008/recording-inbox/blob/master/docs/setup-macos.md), and FunASR showcase [#3294](https://github.com/modelscope/FunASR/issues/3294). |
| [Pipecat](https://github.com/pipecat-ai/pipecat) | A local `FunASRSTTService` backed by SenseVoice for voice and multimodal agent pipelines, with transcription and voice-agent examples. | [FunASR service docs](https://docs.pipecat.ai/api-reference/server/services/stt/funasr), [transcription example](https://github.com/pipecat-ai/pipecat/blob/main/examples/transcription/transcription-funasr.py), [voice-agent example](https://github.com/pipecat-ai/pipecat/blob/main/examples/voice/voice-funasr.py), and merged [#4844](https://github.com/pipecat-ai/pipecat/pull/4844). |
| [xiaozhi-esp32-server](https://github.com/xinnan-tech/xiaozhi-esp32-server) | The default local ASR provider uses FunASR with SenseVoiceSmall; recognition language can be set to `auto`, `zh`, `en`, `ja`, `ko`, or `yue`. A separate FunASR runtime-server provider is also available. | [Provider implementation](https://github.com/xinnan-tech/xiaozhi-esp32-server/blob/main/main/xiaozhi-server/core/providers/asr/fun_local.py), [configuration](https://github.com/xinnan-tech/xiaozhi-esp32-server/blob/main/main/xiaozhi-server/config.yaml), and merged [#3255](https://github.com/xinnan-tech/xiaozhi-esp32-server/pull/3255). |
| [AutoSubs](https://github.com/tmoroney/auto-subs) | An on-device int8 ONNX SenseVoice engine for subtitle generation in DaVinci Resolve, Premiere, and After Effects. | [SenseVoice model notes](https://github.com/tmoroney/auto-subs#sensevoice), [engine source](https://github.com/tmoroney/auto-subs/blob/main/AutoSubs-App/src-tauri/crates/transcription-engine/src/engines/sense_voice/mod.rs), and merged [#629](https://github.com/tmoroney/auto-subs/pull/629). |
| [TMSpeech](https://github.com/jxlpzqc/TMSpeech) | A Windows meeting subtitle and translation app that can run Fun-ASR-Nano INT8 through its external-command recognizer. Silero VAD completes each utterance before Nano decoding, while the existing low-cost C# streaming recognizer remains available. | [Fun-ASR-Nano setup](https://github.com/jxlpzqc/TMSpeech/blob/master/README.md#%E4%BD%BF%E7%94%A8-fun-asr-nano), [recognizer source](https://github.com/jxlpzqc/TMSpeech/blob/master/external_recognizer/simulate-streaming-funasr-nano.py), and merged [#110](https://github.com/jxlpzqc/TMSpeech/pull/110). |
| [SmartSub](https://github.com/buxuku/SmartSub) | A cross-platform desktop app for local transcription, subtitle translation, dubbing, and video export. Its offline FunASR engine runs SenseVoice and Paraformer through the bundled sherpa-onnx runtime, with in-app model downloads and folder import. | [Project README](https://github.com/buxuku/SmartSub#readme), [FunASR resource panel](https://github.com/buxuku/SmartSub/blob/main/renderer/components/resources/FunasrModelSection.tsx), and merged download-recovery guidance [#392](https://github.com/buxuku/SmartSub/pull/392). |
| [clowder-ai](https://github.com/zts212653/clowder-ai) | A local AI service launcher whose `whisper-stt` slot now includes Qwen3-ASR as a backend model variant, making local ASR setup visible without adding a separate speech service. | [Service manifest](https://github.com/zts212653/clowder-ai/blob/main/packages/cli/src/services/service-manifest.ts), [recommendation matrix](https://github.com/zts212653/clowder-ai/blob/main/packages/cli/src/services/recommendation-matrix.yaml), and merged [#1083](https://github.com/zts212653/clowder-ai/pull/1083). |
| [QuQu](https://github.com/yan5xu/ququ) | A Chinese desktop voice-to-text workflow and open-source Wispr Flow alternative with a local FunASR Paraformer pipeline, bundled `funasr_server.py`, VAD, punctuation restoration, and optional LLM text optimization. | [Project README](https://github.com/yan5xu/ququ#readme), [FunASR server](https://github.com/yan5xu/ququ/blob/main/funasr_server.py), and [package metadata](https://github.com/yan5xu/ququ/blob/main/package.json). |
| [OpenLess](https://github.com/Open-Less/openless) | An open-source macOS and Windows voice input app whose unified Bailian ASR provider exposes Fun-ASR-Flash recorded-file transcription alongside realtime ASR choices for cursor dictation and AI-prompt workflows. | [Project README](https://github.com/Open-Less/openless#readme), [DashScope multimodal ASR provider](https://github.com/Open-Less/openless/blob/beta/openless-all/app/crates/openless-core/src/asr/dashscope_multimodal.rs), [provider settings copy](https://github.com/Open-Less/openless/blob/beta/openless-all/app/src/i18n/en.ts), and merged [#793](https://github.com/Open-Less/openless/pull/793). |
| [OmniVoice Studio](https://github.com/debpalash/OmniVoice-Studio) | A local voice-cloning, dubbing, dictation, and audiobook app with both an OpenAI-compatible remote ASR backend for self-hosted FunASR/SenseVoice servers and a native FunASR/SenseVoice + CAM++ path that keeps speaker identities consistent across whole recordings. | [OpenAI-compatible ASR guide](https://github.com/debpalash/OmniVoice-Studio/blob/main/docs/engines/openai-compatible-asr.md), [FunASR backend](https://github.com/debpalash/OmniVoice-Studio/blob/main/backend/services/asr_backend.py), merged [#1003](https://github.com/debpalash/OmniVoice-Studio/pull/1003), and merged [#1167](https://github.com/debpalash/OmniVoice-Studio/pull/1167). |
| [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) | Dataset preparation and WebUI transcription with Fun-ASR-Nano, SenseVoice, and classic FunASR models. Its merged Qwen3 dependency fix requires `Transformers >=4.51,<5`, preventing `KeyError: qwen3` before Nano transcription starts. | [`funasr_asr.py`](https://github.com/RVC-Boss/GPT-SoVITS/blob/main/tools/asr/funasr_asr.py), runtime fallback [#2801](https://github.com/RVC-Boss/GPT-SoVITS/pull/2801), backend documentation [#2803](https://github.com/RVC-Boss/GPT-SoVITS/pull/2803), and merged Transformers fix [#2824](https://github.com/RVC-Boss/GPT-SoVITS/pull/2824). |
| [AudioNotes](https://github.com/harry0703/AudioNotes) | Audio and video note extraction to structured Markdown with Fun-ASR-MLT-Nano routed through the Fun-ASR Nano inference profile, including cache, batch size, and list-based hotwords. | [Project README](https://github.com/harry0703/AudioNotes#readme), [FunASR service](https://github.com/harry0703/AudioNotes/blob/main/app/services/asr_funasr.py), and merged [#65](https://github.com/harry0703/AudioNotes/pull/65). |
| [Stet](https://github.com/DengNaichen/Stet) | A macOS local dictation app with an in-process Fun-ASR Nano engine, a universal static runtime derived from FunASR's `llama.cpp` path, Settings-managed encoder/decoder/VAD downloads, runtime reuse, and hotword support from the personal dictionary. | [FunASR package notes](https://github.com/DengNaichen/Stet/blob/main/Packages/StetEngine/Vendor/FunASRPackage/README.md), [Fun-ASR Nano spec](https://github.com/DengNaichen/Stet/blob/main/specs/009-fun-asr-nano/spec.md), and merged release [#44](https://github.com/DengNaichen/Stet/pull/44). |
| [NarratoAI](https://github.com/linyqh/NarratoAI) | An AI video narration and editing app whose OpenAI-compatible transcription endpoint can point subtitle generation at a self-hosted FunASR service. | [FunASR subtitle service](https://github.com/linyqh/NarratoAI/blob/main/app/services/fun_asr_subtitle.py), [configuration example](https://github.com/linyqh/NarratoAI/blob/main/config.example.toml), and merged [#259](https://github.com/linyqh/NarratoAI/pull/259). |
| [Buzz](https://github.com/chidiwilliams/buzz) | Generate SRT and VTT subtitles from local video on the desktop. | [Set up local SenseVoice](./buzz.md) |
| [VideoCaptioner](https://github.com/WEIFENG2333/VideoCaptioner) | Create an SRT with local SenseVoice, then add the reviewed captions to an MP4 as a selectable track. | [CLI guide](./agent_integration.md#videocaptioner) |
| [wyoming-faster-whisper](https://github.com/OHF-Voice/wyoming-faster-whisper) | [Use SenseVoiceSmall in Home Assistant](./home_assistant.md) with the Whisper app or a Linux CPU server. Supports Mandarin, Cantonese, English, Japanese and Korean. | [FunASR handler](https://github.com/OHF-Voice/wyoming-faster-whisper/blob/main/wyoming_faster_whisper/funasr_handler.py), [model registry](https://github.com/OHF-Voice/wyoming-faster-whisper/blob/main/wyoming_faster_whisper/models.py), and merged [#95](https://github.com/OHF-Voice/wyoming-faster-whisper/pull/95). |
| [Dify FunASR plugin](https://marketplace.dify.ai/plugin/langgenius/funasr) | Install the official speech-to-text provider and set Server URL to an address the plugin can reach. For a service named `funasr` on the same Docker network, use `http://funasr:8000/v1`. Start with `sensevoice` or select `paraformer`, `paraformer-en` or `fun-asr-nano` to match the server. Presets accept up to 25 MB per file. | [Official plugin source](https://github.com/langgenius/dify-official-plugins/tree/main/models/funasr), [provider implementation](https://github.com/langgenius/dify-official-plugins/blob/main/models/funasr/provider/funasr.py), [0.1.4 setup](https://github.com/langgenius/dify-official-plugins/blob/910192dc6d7f05b557fca1dac77bfeb5870adaaf/models/funasr/README.md) and [integration](https://github.com/langgenius/dify-official-plugins/pull/3281) with [preset support](https://github.com/langgenius/dify-official-plugins/pull/3498). |
| [Langflow](https://github.com/langflow-ai/langflow) | Add **FunASR Transcription** from the published `lfx-bundles` package, upload a recording and return text from a local SenseVoice server. | [Try the sample](../examples/openai_api/WORKFLOWS.md#langflow) · [lfx-bundles](https://pypi.org/project/lfx-bundles/) · [#14225](https://github.com/langflow-ai/langflow/pull/14225) |
| [RAGFlow](https://github.com/infiniflow/ragflow) | A Retrieval-Augmented Generation and agent platform with a local FunASR / SenseVoice speech-to-text provider for self-hosted document and media ingestion workflows, plus hosted Fun-ASR-Flash speech-to-text through the Tongyi-Qianwen provider. | [Provider registration](https://github.com/infiniflow/ragflow/blob/v1.1.0/internal/entity/models/funasr.go), [provider catalog](https://github.com/infiniflow/ragflow/blob/v1.1.0/conf/models/funasr.json), merged [#16473](https://github.com/infiniflow/ragflow/pull/16473), and merged [#16844](https://github.com/infiniflow/ragflow/pull/16844). |
| [LiveTalking](https://github.com/lipku/LiveTalking) | A real-time interactive digital-human server with a local FunASR/SenseVoice ASR server path; the merged fix serializes shared model access so concurrent requests do not race during lazy model loading or `generate()`. | [ASR server](https://github.com/lipku/LiveTalking/blob/main/server/asr_server.py), [project README](https://github.com/lipku/LiveTalking#readme), and merged [#611](https://github.com/lipku/LiveTalking/pull/611). |
| [Sokuji](https://github.com/kizuna-ai-lab/sokuji) | A live speech translation app whose local inference sidecar supports GPU-native SenseVoice through FunASR plus built-in offline Fun-ASR-Nano and Fun-ASR-MLT-Nano catalog cards for CPU/GPU ASR. | [Sidecar model catalog](https://github.com/kizuna-ai-lab/sokuji/blob/main/sidecar/sokuji_sidecar/catalog.py), [native model catalog](https://github.com/kizuna-ai-lab/sokuji/blob/main/src/lib/local-inference/native/nativeCatalog.ts), merged [#268](https://github.com/kizuna-ai-lab/sokuji/pull/268), merged [#270](https://github.com/kizuna-ai-lab/sokuji/pull/270), and merged [#329](https://github.com/kizuna-ai-lab/sokuji/pull/329). |
| [SayIt](https://github.com/crosswk/SayIt) | A local voice-input assistant with FunASR and SenseVoice ASR modes; the merged hotword clarification documents which modes support FunASR hotwords so users can choose the right backend before recording. | [Project README](https://github.com/crosswk/SayIt#readme), [ASR package](https://github.com/crosswk/SayIt/tree/main/packages/asr), and merged [#23](https://github.com/crosswk/SayIt/pull/23). |
| <a id="votype"></a>[VoType](https://github.com/stillcuriouscat/votype) | Voice typing for Ubuntu 24.04 and 26.04: press a shortcut to start and again to type at the cursor. VoType installs its own recognizer; to use SenseVoice instead, run `funasr-server` and, on the VoType settings page under "Primary ASR service", enter `http://127.0.0.1:8000/v1` and the model `sensevoice`. | [Install](https://github.com/stillcuriouscat/votype/blob/v2.0.0/README.md#install-and-upgrade), [using another recognizer](https://github.com/stillcuriouscat/votype/blob/v2.0.0/README.md#use-another-speech-recognizer) and the [request format](https://github.com/stillcuriouscat/votype/blob/v2.0.0/docs/reference.md#external-services). |
| [VocaLinux](https://github.com/jatinkrmalik/vocalinux) | An offline Linux dictation app whose remote ASR engine can connect to self-hosted FunASR or SenseVoice OpenAI-compatible endpoints. | [Remote ASR guide](https://github.com/jatinkrmalik/vocalinux/blob/main/docs/HTTP_REMOTE.md), [recognition manager](https://github.com/jatinkrmalik/vocalinux/blob/main/src/vocalinux/speech_recognition/recognition_manager.py), and merged [#468](https://github.com/jatinkrmalik/vocalinux/pull/468). |
| [VocoType-linux](https://github.com/LeonardNJU/VocoType-linux) | A Linux desktop dictation workflow whose IBus integration can run a FunASR-backed system Python ASR runtime; the merged validation fix keeps the desktop input path reproducible instead of depending on an interactive shell environment. | [Project README](https://github.com/LeonardNJU/VocoType-linux#readme), [IBus engine](https://github.com/LeonardNJU/VocoType-linux/tree/main/ibus_engine), and merged [#32](https://github.com/LeonardNJU/VocoType-linux/pull/32). |
| [TranscriptionSuite](https://github.com/homelab-00/TranscriptionSuite) | A local private speech-to-text desktop/server app with a SenseVoice/FunASR backend, OpenAI-compatible audio routes, and CAM++ diarization support. | [SenseVoice backend](https://github.com/homelab-00/TranscriptionSuite/blob/main/server/backend/core/stt/backends/sensevoice_backend.py), [OpenAI audio route](https://github.com/homelab-00/TranscriptionSuite/blob/main/server/backend/api/routes/openai_audio.py), merged [#198](https://github.com/homelab-00/TranscriptionSuite/pull/198), and merged [#201](https://github.com/homelab-00/TranscriptionSuite/pull/201). |

## Model serving and runtimes

| Project | What is integrated | Start here |
|---|---|---|
| [Xinference](https://github.com/xorbitsai/inference) | Built-in audio model specifications for SenseVoiceSmall, Fun-ASR-Nano-2512, and Fun-ASR-MLT-Nano-2512 through Xinference's unified inference API. | [Audio model specifications](https://github.com/xorbitsai/inference/tree/main/xinference/model/audio/models) and the FunASR 1.3 compatibility update in merged [#5140](https://github.com/xorbitsai/inference/pull/5140). |
| [MLX Audio](https://github.com/Blaizzy/mlx-audio) | Apple Silicon-native Fun-ASR-Nano conversion and transcription through Python, CLI, and the OpenAI-compatible `POST /v1/audio/transcriptions` endpoint, including language hints and hotwords/context. The current public checkpoint path is transcription-only: it emits no timestamps, and VAD or diarization must run separately. | [Fun-ASR-Nano model guide](https://github.com/Blaizzy/mlx-audio/blob/main/docs/models/stt/fun-asr-nano.md), [server guide](https://github.com/Blaizzy/mlx-audio/blob/main/docs/guides/web-ui-api-server.md), and merged hotword support [#885](https://github.com/Blaizzy/mlx-audio/pull/885). |
| [OpenMAIC](https://github.com/THU-MAIC/OpenMAIC) | Local speech recognition for a self-hosted classroom. | [Voice setup and microphone test](#openmaic) · [#1044](https://github.com/THU-MAIC/OpenMAIC/pull/1044) |
| [Optimum Intel](https://github.com/huggingface/optimum-intel) | OpenVINO export and inference support for Fun-ASR models through Hugging Face Optimum Intel, including FunASR-specific modeling and ASR/export/quantization coverage. | [FunASR OpenVINO modeling](https://github.com/huggingface/optimum-intel/blob/main/optimum/intel/openvino/modeling_funasr.py), [provider catalog](https://github.com/huggingface/optimum-intel/blob/main/docs/source/openvino/models.mdx), and merged [#1801](https://github.com/huggingface/optimum-intel/pull/1801). |
| [OpenVINO Notebooks](https://github.com/openvinotoolkit/openvino_notebooks) | Official OpenVINO tutorial material for FunASR-Nano, including helper code and NPU device fixes for running the notebook on Intel acceleration paths. | [FunASR-Nano notebook](https://github.com/openvinotoolkit/openvino_notebooks/tree/latest/notebooks/funasr-nano), [OpenVINO FunASR helper](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/notebooks/funasr-nano/ov_funasr_helper.py), merged [#3497](https://github.com/openvinotoolkit/openvino_notebooks/pull/3497), and NPU fix [#3517](https://github.com/openvinotoolkit/openvino_notebooks/pull/3517). |
| [SGLang Omni](https://github.com/sgl-project/sglang-omni) | A multi-stage pipeline runtime for omni models with built-in Fun-ASR and MOSS-Transcribe-Diarize support, OpenAI-compatible serving, cookbook docs, benchmark tasks, and formatted output tests. | [Fun-ASR cookbook](https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/fun_asr.md), [Fun-ASR model runtime](https://github.com/sgl-project/sglang-omni/tree/main/sglang_omni/models/fun_asr), merged Fun-ASR [#1078](https://github.com/sgl-project/sglang-omni/pull/1078) and [#1079](https://github.com/sgl-project/sglang-omni/pull/1079), plus merged native MOSS pipeline and H100 validation [#914](https://github.com/sgl-project/sglang-omni/pull/914). |
| [Fun-ASR-vLLM](https://github.com/yuekaizhang/Fun-ASR-vllm) | Community vLLM inference for Fun-ASR-Nano and Fun-ASR-MLT-Nano, including batch evaluation and NVIDIA Triton deployment. | [Setup and benchmarks](https://github.com/yuekaizhang/Fun-ASR-vllm#readme) and the deterministic ASR decoding fix in merged [#20](https://github.com/yuekaizhang/Fun-ASR-vllm/pull/20). |
| [vad-burn](https://github.com/di-osc/vad-burn) | FSMN VAD inference in pure Rust with Python bindings, including offline, streaming, and CPU-only modes. | [Project README](https://github.com/di-osc/vad-burn#readme) and the FunASR showcase in [#3106](https://github.com/modelscope/FunASR/issues/3106). |

## Discovery lists

| Project | What is integrated | Start here |
|---|---|---|
| [awesome-python](https://github.com/vinta/awesome-python) | SenseVoice is listed in the Speech Recognition section of one of the largest Python resource directories, making it easier for Python developers to discover local multilingual ASR. | [Project README](https://github.com/vinta/awesome-python#readme) and merged [#3246](https://github.com/vinta/awesome-python/pull/3246). |
| [speech-trident](https://github.com/ga642381/speech-trident) | SenseVoice is listed among speech/audio language models in a curated speech LLM, representation learning, and codec model directory. | [Project README](https://github.com/ga642381/speech-trident#readme) and merged [#31](https://github.com/ga642381/speech-trident/pull/31). |
| [voiceai](https://github.com/mahimairaja/voiceai) | A voice-AI agent resource map that lists FunASR and SenseVoice in its Speech-to-text (STT / ASR) section, pointing agent builders toward self-hosted local ASR and multilingual speech understanding options. | [English README](https://github.com/mahimairaja/voiceai#readme), [Chinese README](https://github.com/mahimairaja/voiceai/blob/main/README_zh.md), and merged [#16](https://github.com/mahimairaja/voiceai/pull/16). |
| [Large-Audio-Models](https://github.com/liusongxiang/Large-Audio-Models) | An audio-domain foundation-model directory that lists the FunAudioLLM voice understanding and generation paper with SenseVoice code, helping speech, singing, and music model readers discover the project. | [Project README](https://github.com/liusongxiang/Large-Audio-Models#readme) and merged [#26](https://github.com/liusongxiang/Large-Audio-Models/pull/26). |
| [Neural-Codec-and-Speech-Language-Models](https://github.com/LqNoob/Neural-Codec-and-Speech-Language-Models) | A neural codec, TTS, and speech-language-model directory that lists both Fun-ASR-Nano and SenseVoice for readers comparing ASR and speech-understanding models. | [Project README](https://github.com/LqNoob/Neural-Codec-and-Speech-Language-Models#readme) and merged [#4](https://github.com/LqNoob/Neural-Codec-and-Speech-Language-Models/pull/4). |
| [awesome-LLM-resources](https://github.com/WangRongsheng/awesome-LLM-resources) | A Chinese LLM resource directory that lists FunASR and SenseVoice in its STT / ASR resources, giving multimodal and speech-tool readers another maintained discovery path. | [Project README](https://github.com/WangRongsheng/awesome-LLM-resources#readme) and merged [#162](https://github.com/WangRongsheng/awesome-LLM-resources/pull/162). |

## Before adopting an integration

- Follow the upstream project's installation and release notes; do not assume its dependency versions match FunASR `main`.
- Validate the exact model, language, audio format, and hardware path you plan to deploy.
- Report application or adapter bugs to the integration project. Report reproducible core FunASR model or runtime bugs to [FunASR issues](https://github.com/modelscope/FunASR/issues).

## Add your project

If you maintain a FunASR integration, open a [showcase issue](https://github.com/modelscope/FunASR/issues/new?template=showcase.md) with:

- repository link and maintenance status
- supported FunASR model or runtime path
- install and minimal usage instructions
- a merged change, release, benchmark, or other reproducible validation
- a note about whether the project is official, community-maintained, or experimental
