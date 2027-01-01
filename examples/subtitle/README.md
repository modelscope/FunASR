# FunASR Subtitle Generator

Generate SRT/VTT subtitles from audio/video files.

To add a selectable subtitle track to an MP4, follow the [VideoCaptioner guide](../../docs/agent_integration.md#videocaptioner) ([中文](../../docs/agent_integration_zh.md#videocaptioner)).

Already have a native offline JSONL result with sentence timestamps? Use the
[JSONL-to-SRT example](../../runtime/docs/onnxruntime_binary_output.md#convert-a-single-recording-to-srt-no-python)
instead. It does not rerun recognition or require Python.

## Edit SenseVoice captions in Concat

From the FunASR repository root, run the following command to create a **new**
[Concat](https://github.com/jub0t/Concat/releases) project with the source video
and a separate track of editable captions. You need the Concat desktop executable
with [headless mode](https://github.com/jub0t/Concat/blob/main/docs/MCP.md),
FFmpeg (including `ffprobe`), and Python. Set `--concat "/path/to/concat"` if
the executable is outside your PATH.

```bash
python -m pip install torch torchaudio funasr
python examples/subtitle/concat_project.py talk.mp4 "$HOME/Talk with captions"
```

The first run downloads the SenseVoice models. Recognition runs on the CPU.
Open the new folder in Concat to edit the text or timing. Keep the original
video in place. The project references it. Choose an unused folder name under
your home directory, with an existing parent.

For multiple videos, transcribe them together and reuse the SRT files.
This avoids reloading the model for each video. Use distinct filenames.

```bash
funasr first.mp4 second.mp4 --model sensevoice --device cpu -f srt -o ./subs
for clip in first second; do
  python examples/subtitle/concat_project.py "$clip.mp4" "$HOME/$clip edit" --srt "subs/$clip.srt"
done
```

The `--srt` path skips recognition and accepts numbered UTF-8 FunASR cues.
Each title uses the time range of one cue. For an existing edit, generate
the SRT from the final mix and use **Captions → Import SRT…** in Concat.

## Usage

```bash
# Basic (auto-detect language)
python generate_subtitle.py video.mp4

# With speaker labels
python generate_subtitle.py meeting.wav --spk

# VTT format
python generate_subtitle.py podcast.mp3 --format vtt

# Use specific model
python generate_subtitle.py audio.wav --model paraformer-zh

# Nano uses its own punctuation and speech boundaries from VAD.
python generate_subtitle.py audio.wav --model FunAudioLLM/Fun-ASR-Nano-2512 --device cpu

# CPU mode
python generate_subtitle.py audio.wav --device cpu

# Preserve raw model sentence boundaries
python generate_subtitle.py audio.wav --segment-mode sentence

# Use shorter VAD segments when memory is limited
python generate_subtitle.py audio.wav --max-single-segment-time 30000
```

## Output Example (SRT)

```
1
00:00:00,420 --> 00:00:03,800
[Speaker 0] Let's discuss the Q3 plan.

2
00:00:04,200 --> 00:00:07,100
[Speaker 1] Sounds good. I have three points.
```

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--format` | srt | Output format: srt or vtt |
| `--segment-mode` | readable | Cue grouping: readable or raw sentence boundaries |
| `--model` | SenseVoiceSmall | ASR model |
| `--device` | cuda | Device: cuda or cpu |
| `--max-single-segment-time` | 60000 | Maximum VAD segment length in milliseconds; reduce it when memory is limited |
| `--spk` | off | Add speaker labels |
| `--lang` | auto | Language hint |
| `-o` | input.srt | Output path |

Readable mode joins only adjacent short or continuation cues within bounded
gap, duration, length, and speaker limits. It does not rewrite recognized text
or punctuation.

The default 60-second VAD limit gives subtitle generation more context at
speech boundaries. For memory-constrained machines, lower it explicitly (for
example, `--max-single-segment-time 30000`).

## Korean subtitles with SenseVoiceSmall

Use the script and the FunASR package from the same checkout. In your Python
environment, run `python -m pip install -e .` from the repository root.
Then change to `examples/subtitle` and set the language explicitly.
The first run needs the SenseVoiceSmall and FSMN-VAD model files.

```bash
python generate_subtitle.py meeting.wav --lang ko --device cpu --format vtt
funasr meeting.wav --language ko --device cpu -f srt -o subs
funasr meeting.wav --language ko --device cpu -f tsv -o subs
```

The default SenseVoice model keeps speech segments from the voice activity
detector (VAD) and skips the extra punctuation model. Readable SRT and VTT
can split a long segment at spaces using the model's timestamps. For example,
`명확하게 구분하는` can break between the two words, keeping `명확하게`
together. If the timing cannot be aligned, the segment stays intact and may
be longer than eight seconds. Use TSV or sentence mode for one row or cue per
speech segment. Automatic language detection keeps its existing behavior.

## When only some speech segments have word times

When calling `model.generate` with VAD and SenseVoiceSmall, pass
`output_timestamp=True` and `sentence_timestamp=True`. For each
`result` in the returned list, check whether all segments have word
times. If one segment has text but no usable alignment and another has word times,
read `result["sentence_info"]` for the complete sequence of cues.
Use each cue's `start` and `end` in milliseconds. The unaligned cue
uses the VAD interval and has an empty `timestamp` list. Aligned cues
keep their first and last word times, already offset into the recording.

For example, a segment containing `go` at 100–900 ms followed by `B2`
with word times at 1150–1250 and 1250–1450 ms yields these cue ranges.

| Cue text | Start (ms) | End (ms) | Word times (ms) |
| --- | ---: | ---: | --- |
| `go` | 100 | 900 | `[]` |
| `B2` | 1150 | 1450 | `[[1150, 1250], [1250, 1450]]` |

In this fallback, cue text comes from the original speech segments.
The full transcript may include added punctuation. The top-level
`words` and `timestamp` lists cover only the aligned parts, so pairing
them with words from the full transcript can shift subtitles to a later speaker.
If you explicitly select `spk_mode="vad_segment"` for diarization, the
speaker records retain the full VAD intervals and original text tags.

## Install

```bash
pip install funasr
```
