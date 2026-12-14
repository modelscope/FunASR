# FunASR Subtitle Generator

Generate SRT/VTT subtitles from audio/video files.

Already have a native offline JSONL result with sentence timestamps? Use the
[JSONL-to-SRT example](../../runtime/docs/onnxruntime_binary_output.md#convert-a-single-recording-to-srt-no-python)
instead. It does not rerun recognition or require Python.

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

## Install

```bash
pip install funasr
```
