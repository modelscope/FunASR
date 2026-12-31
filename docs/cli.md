# Command-Line Interface

[中文](cli_zh.md) | [Python SDK](python_api.md) | [Model selection](model_selection.md)

Use `funasr` to transcribe local audio or video files, write structured results, or produce
subtitles. This guide follows the parser and formatter in
[`funasr/cli.py`](../funasr/cli.py); it is not the HTTP server or the Hydra CLI.

## Basic Usage

Transcribe one file with the default `sensevoice` model, or select a CLI alias:

```bash
funasr audio.wav
funasr audio.wav --model paraformer
funasr audio.wav --device cpu
```

Jump to [structured JSON](#json), [multiple files](#advanced-examples),
[MP4 to SRT](#mp4-to-srt), [SRT subtitles](#srt), [WebVTT for browsers](#vtt), [stereo calls](#stereo-calls)
or [interviews with speaker labels](#speakers-and-hotwords).
Inputs must be existing local files. Download remote audio yourself first; the
CLI does not accept an audio URL as its positional input.

## MP4 to SRT

**Already have subtitles?** [Open the local editor](https://funaudiollm-sensevoice-web.static.hf.space/?demo=edit)
and drop in a plain UTF-8 SRT or WebVTT file (up to 1 MB and 2,000 cues).
To check the timing, drop in the matching video too. Both files stay on your
device. No model download or second transcription is needed.

Save the [nine-second Mandarin sample](https://funaudiollm-sensevoice-web.static.hf.space/example/chapters.mp4) as `chapters.mp4`, or substitute
your own video with a single audio track. Run the commands in the video folder.
Skip the first line if you have matching PyTorch and torchaudio builds.
Check that `ffmpeg -version` works. With a working installation, run just the last line.

```bash
python -m pip install torch torchaudio
python -m pip install -U funasr
funasr chapters.mp4 --device cpu -f srt -o ./subs
```

Open **`subs/chapters.srt`** or load it as a subtitle track in your player.
Our CPU run produced three cues, starting with “这并不是告别，”.
[Play the same video](https://funaudiollm-sensevoice-web.static.hf.space/?demo=video) to check the words and timing.
The first run downloads SenseVoiceSmall, FSMN-VAD and a punctuation model.
Check that the audio starts with the video. For multiple tracks, select the
intended one with FFmpeg first. For example, `-map 0:a:1` selects the second audio track.

**Optional sample download with yt-dlp.** Run these two lines in an empty
folder, then run the transcription command above. You can substitute a direct
MP4 URL you have permission to download. This selector requires audio and video
in the same file.

```bash
python -m pip install -U yt-dlp
yt-dlp --ignore-config --no-playlist --no-overwrites -f "best[ext=mp4]" -o "chapters.%(ext)s" "https://funaudiollm-sensevoice-web.static.hf.space/example/chapters.mp4"
```

**For a web player**, convert the existing SRT with FFmpeg. The `-n` flag
prevents overwriting a VTT file.

```bash
ffmpeg -n -i subs/chapters.srt subs/chapters.vtt
```

If `funasr --help` lists `vtt`, you can also [export WebVTT directly](#vtt).
With the repository's main branch, `python -m pip install imageio-ffmpeg`
provides a decoder for FunASR when FFmpeg is missing from PATH.
The conversion command above still needs `ffmpeg` on PATH.

### yt-dlp

**Download a video and generate local subtitles in one command.** The
[FunASR plugin](https://www.funasr.com/assets/downloads/funasr-yt-dlp.zip)
runs after yt-dlp moves the media to its final folder. It works even if the
source has no caption track.

First check that `funasr --help` and `ffmpeg -version` work. In an empty
folder, install yt-dlp and save the plugin in its own directory. Leave the ZIP
intact. Only load plugins you trust. [Read the source](../integrations/yt-dlp/yt_dlp_plugins/postprocessor/funasr.py).

```bash
python -m pip install -U yt-dlp
curl -fL --create-dirs -o plugins/funasr-yt-dlp.zip https://www.funasr.com/assets/downloads/funasr-yt-dlp.zip
```

Run this for the sample or substitute a video you have permission to download.
Keep the plugin directory and change the output name for each new video.

```bash
yt-dlp --ignore-config --no-playlist --no-overwrites --plugin-dirs plugins --use-postprocessor "FunASR:when=after_move" -f "best[ext=mp4]" -o "lesson.%(ext)s" "https://funaudiollm-sensevoice-web.static.hf.space/example/chapters.mp4"
```

Open **`lesson.mp4`** with **`lesson.srt`** in the same folder. SenseVoice
runs on the CPU by default. The first run downloads model weights. Existing
SRT files are preserved. If no speech is detected, no SRT is created.
To use another model, replace the quoted option with
`"FunASR:when=after_move;model=fun-asr-nano;device=cuda:0"` on a suitable GPU.

## Multilingual transcription on CPU

Save a short Arabic recording as `clip.wav`. In the same directory, run the
following to create **`subs/clip.srt`**. Skip the first install if you already
have compatible PyTorch and torchaudio builds. The first run downloads
MLT-Nano (about 2 GB) and FSMN-VAD. You can use the published package on CPU
without a source checkout or vLLM.

```bash
python -m pip install torch torchaudio
python -m pip install -U funasr
funasr clip.wav --device cpu --hub hf --model fun-asr-mlt-nano --language ar -f srt -o ./subs
```

**Optional local API.** To transcribe multiple requests with the same loaded
model, start the server in that environment.

```bash
python -m pip install fastapi uvicorn python-multipart
funasr-server --host 127.0.0.1 --device cpu --hub hf --model fun-asr-mlt-nano
```

In another terminal, run the following in the directory containing `clip.wav`.
Keep this unauthenticated server on loopback.

```bash
curl -sS http://127.0.0.1:8000/v1/audio/transcriptions -F file=@clip.wav -F model=fun-asr-mlt-nano -F language=ar -F response_format=verbose_json
```

Replace `ar` in both commands with a language code from this list.

`zh en yue ja ko vi id th ms fil ar hi bg hr cs da nl et fi el hu ga lv lt mt pl pt ro sk sl sv`

Spanish, French, German, Italian and Russian are outside this checkpoint's
31 published languages. Automatic recognition on a particular clip does
not establish support for that language.

In the FunASR CLI and packaged server, omit the hint or use `auto` for automatic recognition. `tl` is also accepted
for `fil`. Unsupported codes produce a CLI usage error or HTTP 400.
The packaged server uses this preset for `/asr`, `whisper-1` and omitted
`model` when started as above. The separate example server has its own models.

MLT-Nano generates punctuation. FSMN-VAD provides speech intervals for
subtitles and JSON segments. These intervals do not supply word alignment.
Try clean Modern Standard Arabic first. Check short replies, names, numbers
and room noise on your own audio. See the
[Arabic examples and limitations](https://github.com/QwenAudio/Fun-ASR/blob/main/docs/arabic.md).

## Installation

Install FunASR in your chosen Python environment, following the
[installation guide](installation/installation.md) for prerequisites and optional
model dependencies. These are usage commands, not a clean-install validation:

```bash
python -m pip install funasr
funasr --help
funasr --version
```

The selected models and VAD/punctuation/speaker components may download on first
use. They need working hub access or a populated cache, enough memory, and the
dependencies required by that checkpoint. `--hub ms` is the default; use `--hub hf`
to select Hugging Face. Device selection is `cuda:0` when PyTorch reports CUDA
available, otherwise `cpu`; use `--device` to override it. This availability check
does not guarantee enough GPU memory or a compatible model environment.

## Output Formats

### text (default)

Plain transcription text, one result per input file. Rich `<|...|>` model tags are
removed, so this is not an emotion/event-tag output interface.

```bash
funasr audio.wav -f text -o ./transcripts
```

Without `-o`, the CLI writes results to stdout. It directs Python diagnostics
from model loading and transcription to stderr. `--verbose` adds loading and
timing details there. Keep stderr separate when piping a result to another program.

If a package or audio backend prints a notice before the JSON or the first
subtitle cue, use `-o` and read the generated file. This also avoids shell
encoding changes when saving multilingual subtitles.

### json

```bash
funasr audio.wav --timestamps -f json | jq -r '.text'
funasr audio.wav --timestamps -f json -o ./results
jq '.text' ./results/audio.json
```

This is an **illustrative formatter fixture**, not a measured transcription,
performance result, or promise that every model returns these optional fields:

```json
{
  "text": "Example.",
  "segments": [
    {"start": 0, "end": 1200, "text": "Example.", "timestamp": [[0, 1200]]}
  ],
  "timestamps": [[0, 1200]],
  "file": "audio.wav",
  "model": "sensevoice",
  "language": "auto",
  "audio_duration_s": 1.2,
  "processing_s": 0.01
}
```

| Field | Meaning |
|-------|---------|
| `text` | Cleaned transcription text. |
| `segments` | Included only when nonempty `sentence_info` produces segments. `start`/`end` are copied from the SDK (milliseconds for the sentence contract); text is cleaned. The per-segment `timestamp` can be null. |
| `timestamps` | Optional top-level model timestamp data retained with `--timestamps`. The CLI does not normalize it to a universal word schema. Pair arrays in this example are milliseconds; model-specific dictionary timestamp representations may use seconds. |
| `file` | Input basename, not its full path. |
| `model` | Selected CLI alias, not an immutable checkpoint revision. |
| `language` | Supplied hint or `auto` when omitted; not a detected-language result. |
| `audio_duration_s` | Audio metadata duration in seconds, rounded to three decimals; null if `soundfile.info` cannot read it. |
| `processing_s` | Per-file elapsed seconds around generation, rounded to three decimals. Excludes initial model loading and output formatting/writing; not end-to-end latency. |

`--timestamps` retains timestamps already returned by the model. It does **not**
request alignment or guarantee word-level timestamps. In JSON without this flag,
the top-level field is omitted, but nested segment timestamps can remain. Plain
text does not display timestamps. See [the SDK output contract](python_api.md)
for model-dependent results.

## Advanced Examples

### Multiple formats from one transcription

Check `funasr --help` for `--also-save`. If it's missing, run once per format
with `-f` or install from the repository's `main` branch.

Use `funasr meeting.wav -f json --also-save srt --also-save vtt -o ./results`
to write three files from one transcription. Repeating a format writes it once.
Any timed format enables timing for the shared inference, including its model-specific
punctuation and VAD settings. Readable subtitle grouping applies only to SRT and
WebVTT. JSON and TSV keep the original sentence boundaries. Add `--timestamps`
to include available top-level timestamps in JSON.

Existing output files can be replaced. If the CLI detects a conflict after
transcription, it stops without rolling back files already written.

### Multiple Files

```bash
funasr first.wav second.wav -f json -o ./results
funasr ./*.wav -f srt -o ./subs
```

One model instance is reused, and files are processed sequentially with
`batch_size=1`. The shell expands the glob; this is not parallel batch inference.
Outputs use each input's basename without its extension plus `.txt`, `.json`,
`.srt`, `.vtt`, or `.tsv`. The output directory is created when needed. Use distinct stems.
For example, `clip.mp4` and `clip.webm` would both produce `clip.srt`. The main branch
reports this conflict before loading the model. Older builds may overwrite results,
and files from previous runs can still be overwritten.

Without `-o`, multiple JSON results are separate pretty-printed objects, **not** a
JSON array or JSONL stream.

The CLI checks all input paths before loading the model. If any path is missing
or points to a directory, the CLI stops with exit code 1 and writes no output
files for the batch. There is no resume or transactional batch option.

### srt

```bash
funasr audio.wav -f srt -o ./subs
funasr audio.wav -f srt --subtitle-segment-mode sentence -o ./raw-subs
```

SRT uses `HH:MM:SS,mmm` cue times. SRT, WebVTT and TSV request
`sentence_timestamp`, `output_timestamp`, and `return_time_stamps` from the SDK.
The default SenseVoice subtitle path also adds `ct-punc`; output still depends on
the model returning usable `sentence_info` and timing data.

The default `readable` mode groups eligible adjacent cues with a gap of at most
500 ms, a combined duration of at most 8 seconds, and at most 42 characters,
without crossing a known speaker change. Long cues are split only when their
available timestamps can support text alignment. These are grouping targets,
not a guarantee that every cue fits: unalignable or indivisible text can remain
over the limits. The CLI does not invent evenly spaced word timestamps.
`sentence` mode keeps raw model sentence boundaries. JSON and TSV are not grouped.

For `--model fun-asr-nano` without `--spk` or `--speakers`, readable
SRT and WebVTT can also split a single speech segment at pauses of at least one second. This requires a safe text
boundary and token times that match the segment. Use
`--subtitle-segment-mode sentence` to keep the original segment intact.

Without sentence segments, SRT falls back to one cue using available timestamp
bounds, then audio duration. If neither is available, the fallback can have zero
duration; inspect timing before publishing subtitles.

### vtt

**Add captions to a video on your website.** If `funasr --help` lists `vtt`,
run this command. Otherwise, follow [MP4 to SRT](#mp4-to-srt) to create
the subtitles and convert them to WebVTT.

```bash
funasr chapters.mp4 --device cpu -f vtt -o ./subs
```

Serve the page, video and `subs/chapters.vtt` from the same origin. Serve the
UTF-8 caption file as `text/vtt`. Set `srclang` and `label` to match the recording.

```html
<video controls src="chapters.mp4">
  <track kind="captions" src="subs/chapters.vtt" srclang="zh" label="Mandarin" default>
</video>
```

- Check the file for a `WEBVTT` header and times like `00:00:01.250`.
  Silence yields just the header. If speech has no usable timing, the CLI
  exits with an error before writing that file.
- WebVTT follows the [SRT grouping rules](#srt). Use `--speakers 2` for
  [two speakers](#speakers-and-hotwords) or `--split-channels` on an
  [original stereo recording](#stereo-calls) to label left and right.
- Omit `-o` to print one track to stdout. Multiple inputs require `-o`.
  For a running service, see [download subtitles over HTTP](../examples/openai_api/README.md#http-subtitles).

### tsv

```bash
funasr audio.wav -f tsv -o ./tables
```

By default TSV has `start`, `end`, and `text` columns, with start/end converted from sentence
milliseconds to seconds at three decimal places. Without segments, it emits one
text row with `0.000` start and end, not inferred alignment.

### Stereo calls

**Does your recorder put the caller on the left and the agent on the right?**
[Listen to an example](https://funaudiollm-sensevoice-web.static.hf.space/?demo=stereo) or save [this 8 kHz WAV](https://funaudiollm-sensevoice-web.static.hf.space/example/alternating.wav) as `call.wav`.
The sample places the same voice on the left, right and left again. The browser
preview uses saved captions. To transcribe the file locally, check
`funasr --help` for `--split-channels`. If it is missing, use the
[source install below](#speakers-and-hotwords) and return to the recording folder.

```bash
funasr call.wav --device cpu --split-channels -f srt -o ./subs
```

Open `subs/call.srt`. In our CPU run, SenseVoiceSmall returned these cues in order:

```text
[L] 这并不是告别
[R] 这是一个篇章的结束
[L] 也是新篇章的开始
```

- L and R identify channels. For voices mixed on one track, use
  [speaker labels](#speakers-and-hotwords) instead. You cannot combine
  `--split-channels` with `--spk` or `--speakers`.
- Choose a two-channel file that SoundFile can read. The model loads once and
  processes each side at the recorded sample rate. Silent tracks produce no cues.
  Simultaneous speech can yield overlapping subtitles. Check the text and timing
  before sharing.
- Use `-f text` for labeled lines, `-f tsv` for a `channel` column or `-f json`
  for `segments[].channel`. Timings stay with their segments so overlapping
  channels can share the same time range.

### Speakers and Hotwords

**Who said what in a two-person interview?** Save `interview.wav` locally.
If `funasr --help` does not list `--speakers`, install from source
using the commands below in a fresh environment with PyTorch and torchaudio.

```bash
git clone --depth 1 https://github.com/modelscope/FunASR.git
cd FunASR
python -m pip install -e .
```

Run these commands from the folder containing the recording.

```bash
funasr interview.wav --device cpu --speakers 2 -f srt -o ./subs
funasr interview.wav --device cpu --speakers auto -f text
```

Open `subs/interview.srt`. Each labeled cue begins with an anonymous ID such as
`[Speaker 0]` or `[Speaker 1]`. The second command estimates the count and prints
one speech segment per line. First use downloads SenseVoiceSmall, FSMN-VAD and CAM++.

In a CPU check using the [Mandarin](https://modelscope.cn/models/iic/SenseVoiceSmall/resolve/master/example/zh.mp3)
and [English](https://modelscope.cn/models/iic/SenseVoiceSmall/resolve/master/example/en.mp3)
samples separated by one second of silence, automatic counting gave both turns
ID 0. With `--speakers 2`, the IDs were 0 and 1 in both playback orders.
This checks one pair of separate turns. Review labels before sharing subtitles.

- If a short interview shows only one speaker, supply the known count (1–15).
  An incorrect count can split one voice across multiple IDs. Brief or overlapping
  turns may still share a label.
  Check stderr for missing labels or a count mismatch. IDs apply to one file only.
- With `--speakers`, the detector uses a 350 ms end-of-speech setting to separate
  nearby turns. One speaker may have several consecutive lines. SenseVoice uses
  these speech boundaries instead of adding a punctuation model. JSON keeps
  the plain transcript and stores IDs in `segments[].speaker`. TSV adds a
  `speaker` column before `text`. The count applies separately to each input.
- Keep `--spk` alone for the original output formats. It adds CAM++ and copies
  `spk` from `sentence_info` into JSON when available. Text, SRT, WebVTT and TSV
  stay unlabeled.

For JSON timestamps, hotwords or a different model, try the following commands.

```bash
funasr meeting.wav --model paraformer --spk --timestamps -f json -o ./meetings
funasr audio.wav --model paraformer --language zh --hotwords "FunASR,达摩院"
funasr audio.wav --hub hf --model fun-asr-nano
```

Hotwords are comma-separated, trimmed, and empty items discarded. The
`paraformer` alias forwards a space-joined `hotword` string; other aliases forward
a `hotwords` list. Recognition support depends on the model, not merely the
parser accepting the option. Only `fun-asr-mlt-nano` checks `--language` against
its supported codes before loading the model.

## Limits

- This is a local-file SDK wrapper, not streaming, a network service, or native
  vLLM serving. See the [deployment matrix](deployment_matrix.md) for those paths.
- The five aliases below are the entire `--model` choice set. Arbitrary hub IDs,
  local model directories, and backend-selection flags are not supported here.
- `moss-transcribe-diarize` is **not** a CLI choice. Use the separate `AutoModel`
  adapter or `funasr-server` path in the [MOSS guide](moss_transcribe_diarize.md),
  with that guide's dependencies and limitations; do not pass it to `--model`.
- The path check does not verify that the audio can be decoded. Inference or
  dependency errors are not converted into a stable JSON error envelope.
- Timing, memory, language coverage, alignment, and speaker quality depend on
  checkpoint, hardware, environment, and audio. This guide makes no speed or
  production-capacity claim.

## Options

`audio` is one or more local file paths. `None` below is the actual parser default,
not a string to supply on the command line.

| Option | Short | Parser default | Meaning / choices |
|--------|-------|----------------|-------------------|
| `--model` | `-m` | `sensevoice` | `sensevoice`, `paraformer`, `paraformer-en`, `fun-asr-nano`, `fun-asr-mlt-nano`. |
| `--hub` | `-H` | `ms` | `ms` (ModelScope) or `hf` (Hugging Face). |
| `--language` | `-l` | `None` | Omitted: no language argument is forwarded. Explicit hints such as `zh`, `en`, `ja`, `ko`, `yue`, `auto` depend on the model. |
| `--device` | | `None` | Automatically `cuda:0` if CUDA is available, otherwise `cpu`; explicit device string overrides this. |
| `--output-format` | `-f` | `text` | `text`, `json`, `srt`, [`vtt`](#vtt), `tsv`. |
| `--subtitle-segment-mode` | | `readable` | `readable` or `sentence` for SRT and WebVTT. |
| `--output-dir` | `-o` | `None` | Write output files here. Required for multiple WebVTT inputs and for `--also-save`. Omit for stdout. |
| `--also-save` | | None | Also write `text`, `json`, `srt`, `vtt` or `tsv` from the same inference. Repeat for more formats. |
| `--timestamps` | | `False` | Retain available top-level timestamps; does not request alignment. |
| `--spk` | | `False` | Add speaker model; JSON speaker fields depend on SDK results. |
| `--speakers` | | `None` | Known count (1–15) or `auto`. Enable `--spk` and include speaker labels. |
| `--split-channels` | | `False` | Transcribe left and right separately, then sort labeled turns by start time. |
| `--hotwords` | | `None` | Comma-separated hints, forwarded according to the model alias. |
| `--verbose` | `-v` | `False` | CLI loading/timing messages to stderr. |
| `--version` | | Not applicable | Print installed FunASR package version and exit, not a model revision. |
| `--help` | `-h` | Not applicable | Print parser help and exit. |

## Models

| CLI alias | ASR model mapping | Scope |
|-----------|-------------------|-------|
| `sensevoice` | `iic/SenseVoiceSmall` | Chinese, English, Japanese, Korean, Cantonese; rich tags are stripped from CLI text. |
| `paraformer` | `paraformer-zh` | Chinese recognition with VAD and punctuation. |
| `paraformer-en` | `paraformer-en` | English recognition; the CLI also adds punctuation. |
| `fun-asr-nano` | `FunAudioLLM/Fun-ASR-Nano-2512` | Chinese, English, Japanese and Chinese dialects/accents; additional model dependencies apply. |
| `fun-asr-mlt-nano` | `FunAudioLLM/Fun-ASR-MLT-Nano-2512` | 31 languages including Arabic, Cantonese and Korean. Speech-level timestamps. |

All five configurations include `fsmn-vad`; speaker and punctuation additions
follow the selected options described above. These mappings do not pin a hub
revision. The separate Fun-ASR-MLT-Nano checkpoint is not selected by the
`fun-asr-nano` alias. For other checkpoints use the [Python SDK](python_api.md)
and [model selection guide](model_selection.md).

## Legacy CLI

The original Hydra-based entry point remains `funasr-hydra`:

```bash
funasr-hydra ++model=paraformer-zh ++input=audio.wav
```

Its `++key=value` configuration is separate from the argparse flags documented
here; do not mix the two syntaxes.
