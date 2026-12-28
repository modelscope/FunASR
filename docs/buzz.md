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
3. Leave **Word-level timings** unchecked for readable subtitles. Select **SRT** under **Export** and click **Run**. You can also select **VTT** and **TXT**.
4. Play the video with the exported subtitles. Current source builds use speech regions detected by SenseVoice's voice activity detector when available. For text alone, the server estimates cue boundaries from clip duration and text length. A cue can span a pause.

<a id="buzz-word-timings"></a>
## Word-level timings and empty subtitles

**The request succeeded but the SRT is empty.** Uncheck **Word-level timings** and rerun the import. With the FunASR 1.5.0 package, the [Buzz 1.4.5 importer](https://github.com/chidiwilliams/buzz/blob/v1.4.5/buzz/transcriber/openai_whisper_api_file_transcriber.py#L193-L285) can receive text without any timed words to export.

**To get word times**, stop the old server. With Git installed, use the current source in the same Python environment and restart the server. Check **Word-level timings** and import the video again.

```bash
python -m pip install -U "funasr @ git+https://github.com/modelscope/FunASR.git" fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --device cpu --model sensevoice --port 8000
```

For a quick API check, run this command in a second terminal with a short recording named `speech.wav`.

```bash
curl -sS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F 'file=@speech.wav' -F model=sensevoice \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

Buzz requests only `word`, so the response contains `words` without `segments`. To also get `segments[].words`, add a second field `-F 'timestamp_granularities[]=segment'`. Each entry has a `word` and its `start` and `end` in seconds from the start of the file. SenseVoice aligns model units, often single Chinese characters. These short cues are useful for editing. For comfortable reading, export whole segments. If alignment is incomplete, the server returns HTTP 422. Retry with the box unchecked.

**Tested on Linux CPU** with the Buzz 1.4.5 file worker and exporter. Both MP4s (5.6 and 14.3 seconds) produced SRT, VTT and TXT with word timing on and off using the source build. The full desktop interface was outside this test.
