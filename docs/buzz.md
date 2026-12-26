[English](buzz.md) | [简体中文](buzz_zh.md)

# Make local video subtitles with Buzz and FunASR

Import an MP4 in [Buzz](https://github.com/chidiwilliams/buzz#installation) and export an SRT file. Buzz extracts the audio and sends it to SenseVoice on the same computer. Start with a short clip and review the text and timing before publishing.

## Start the CPU server

Install [FFmpeg](https://ffmpeg.org/download.html) with `ffprobe`. In a separate Python environment with compatible PyTorch and torchaudio builds, run the following commands. See the [HTTP setup](agent_integration.md#http-server) to create an environment.

```bash
python -m pip install funasr fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --device cpu --model sensevoice --port 8000
```

The first run downloads SenseVoice and the voice activity detector. Keep the terminal open. Visit [the health check](http://127.0.0.1:8000/health) and look for `sensevoice` in `models_loaded`.

## Connect Buzz

Open **Preferences → General** (under **Help** on Linux). These settings apply across Buzz. If you use a hosted provider, restore its settings after this session.

| Field | Local value |
| --- | --- |
| OpenAI base url | `http://127.0.0.1:8000/v1` |
| OpenAI API model | `sensevoice` |
| OpenAI API key | `local` |

Check the base URL before importing. Buzz appends `/audio/transcriptions`. The local server ignores the placeholder key. Keep it bound to `127.0.0.1` and leave cloud credentials out of this setup.

## Export the first subtitles

1. Choose **File → Import File…** and open your video.
2. Set **Model** to **OpenAI Whisper API**, **Task** to **Transcribe** and **Language** to **Detect Language**. If the form asks for an API key, enter `local`.
3. **Leave Word-level timings unchecked.** Select **SRT** under **Export** and click **Run**. You can also select **VTT** and **TXT**.
4. Look beside the video for the exported files. Play back the subtitles and check the cue boundaries. When SenseVoice returns text without timestamps, the server estimates timing from the clip duration and text length. A cue can span a pause.

**Empty SRT despite a successful request?** Disable **Word-level timings** and run again. This SenseVoice path returns segments without individual word times. The [Buzz 1.4.5 file importer](https://github.com/chidiwilliams/buzz/blob/v1.4.5/buzz/transcriber/openai_whisper_api_file_transcriber.py#L193-L285) can skip all segments when that box is checked.

**Verification.** On Linux, we ran the Buzz 1.4.5 file transcription worker and exporter against FunASR 1.4.30 on CPU. Two MP4 files (5.6 and 14.3 seconds) produced SRT, VTT and TXT. With word timings enabled, the longer clip produced an empty SRT. This check covered file processing and export, without launching the full desktop app.
