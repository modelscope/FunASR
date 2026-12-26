[English](./home_assistant.md) | [简体中文](./home_assistant_zh.md)

# Local speech recognition for Home Assistant Assist

Use [SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice) with the FunASR backend in [Wyoming Faster Whisper](https://github.com/OHF-Voice/wyoming-faster-whisper). Choose **one** route below. Both provide speech-to-text for Assist. Keep your existing wake word, conversation agent and text-to-speech settings.

## Home Assistant OS

1. Open **Settings → Apps → Install app** and install **Whisper**. If the app does not offer `funasr` under `stt_library`, update it or use the Linux route.
2. In **Configuration**, change just these [Whisper settings](https://github.com/home-assistant/app-whisper/blob/main/whisper/DOCS.md). This example uses Mandarin. Use `yue` for Cantonese, `en` for English, `ja` for Japanese or `ko` for Korean.

```yaml
stt_library: funasr
model: auto
language: zh
local_files_only: false
```

3. Save and start or restart the app. Let it download the model on first use. Under **Settings → Devices & services**, configure the discovered **Wyoming Protocol** service.
4. Go to [Select the service in Assist](#assist).

## Linux CPU server

Use a separate environment on a Linux host with Python 3.12. Install CPU PyTorch first. The [FunASR extra](https://github.com/OHF-Voice/wyoming-faster-whisper/blob/main/pyproject.toml) supplies the feature extractor but leaves PyTorch to you.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'wyoming-faster-whisper[funasr]'
python -c "from wyoming_faster_whisper.funasr_handler import FunASRTranscriber"

python -m wyoming_faster_whisper \
  --uri tcp://127.0.0.1:10300 \
  --data-dir "$HOME/.cache/wyoming-sensevoice" \
  --stt-library funasr --model auto --language auto --device cpu --debug
```

- Keep the terminal open. Check for `Selected stt-library 'funasr'` and `Ready`. With this backend, `--model auto` selects [FunAudioLLM/SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall). The first run needs access to the model. Once cached, add `--local-files-only` to reuse it offline.
- Already have a complete local snapshot? Replace `--model auto` with `--model /path/to/SenseVoiceSmall --local-files-only`. Keep `SenseVoice` in the path so the [handler](https://github.com/OHF-Voice/wyoming-faster-whisper/blob/main/wyoming_faster_whisper/funasr_handler.py) forwards the requested language. A custom path can advertise extra languages. Use the five listed above.
- The command listens on loopback. For Home Assistant on a different host or in a separate network namespace, replace `127.0.0.1` with the server's reachable private address. Restrict TCP port `10300` to Home Assistant. This endpoint has no authentication or encryption. Logs can contain transcripts even after you remove `--debug`.
- In **Settings → Devices & services → Add integration**, select [Wyoming Protocol](https://www.home-assistant.io/integrations/wyoming/). Enter the server hostname or IP address and port `10300`.

<a id="assist"></a>

## Select the service in Assist

In **Settings → Voice assistants**, edit or add an assistant. Under **Speech-to-text**, select the Wyoming service and the language you speak. It can appear as `faster-whisper` even with FunASR active. The adapter maps `zh-CN` and `zh-TW` to Mandarin and `zh-HK` to Cantonese.

Save, open Assist and ask a question such as “What time is it?” in that language. Check the recognized text first. Keep speech detection enabled. Sending two seconds of digital silence directly to the recognizer once produced `我。` in testing.

<details>
<summary>Optional Linux check with a WAV file before connecting Assist</summary>

Save the [six-second Mandarin sample](https://github.com/QwenAudio/SenseVoice/blob/main/runtime/llama.cpp/tests/sample.wav) as `clip.wav` in the directory containing `.venv`. In a second terminal there, run this against the loopback server. Change the address if you bound it to a LAN interface.

```bash
. .venv/bin/activate
python - <<'PY'
import asyncio
import wave
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient

async def main():
    async with AsyncTcpClient("127.0.0.1", 10300) as client:
        with wave.open("clip.wav", "rb") as wav:
            assert wav.getparams()[:3] == (1, 2, 16000), "Use mono 16-bit PCM at 16 kHz"
            await client.write_event(Transcribe(language="zh-CN").event())
            await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
            while data := wav.readframes(512):
                chunk = AudioChunk(rate=16000, width=2, channels=1, audio=data)
                await client.write_event(chunk.event())
            await client.write_event(AudioStop().event())
        while event := await client.read_event():
            if Transcript.is_type(event.type):
                print(Transcript.from_event(event).text)
                return
            if event.type == "error":
                raise RuntimeError(event.data)
        raise RuntimeError("Disconnected before transcript")

asyncio.run(asyncio.wait_for(main(), 60))
PY
```

The sample returned `我想问我在滨海新区有房。`. For your own short clip, use mono 16-bit PCM at 16 kHz and change `language` to match.

</details>

**Test scope.** On Linux x86-64 CPU, a Wyoming client sent the five SenseVoice example clips to a local server using a cached SenseVoiceSmall snapshot. Each returned text. This checks the protocol and transcription path. The Home Assistant OS steps follow the [official setup guide](https://www.home-assistant.io/voice_control/voice_remote_local_assistant/) and app configuration. The UI and microphone were outside this test.
