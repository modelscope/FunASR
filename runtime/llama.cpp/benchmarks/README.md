# Reproducing the FunASR-vs-whisper.cpp benchmark

Scripts and method behind [`../BENCHMARKS.md`](../BENCHMARKS.md).

## Metric (authoritative FunASR口径)
- **micro-CER** = `Σ edit_distance / Σ reference_chars` over all files (not a per-file mean).
- **normalize_zh**: `re.sub(r'[^\w一-鿿]', '', text).upper()` — drop punctuation/whitespace,
  keep word chars + CJK, upper-case. (SenseVoice meta tags `<|...|>` are stripped first.)
- **RTF** = `Σ compute_time / Σ audio_duration`, model-load time excluded.

`compute_cer.py` implements exactly this:
```bash
python compute_cer.py --refs testset.json --hyp_dir <hyps>/ [--time_file <times>.txt]
```
Run the scorer with Python 3.9 or later. It uses only the standard library.
Each entry in the UTF-8 JSON array has a `ref` string and an `id` or `key`.
Use the same stem in the transcript filename and the optional timing file.
RTF uses pairs with a finite, positive audio duration and a finite, nonnegative
compute time. An invalid pair is excluded from both sums. Its transcript still
counts toward micro-CER.

| Reference | Transcript | Timing line |
| --- | --- | --- |
| `{"id": "clip-a", "ref": "你好", "duration": 2}` | `clip-a.txt` | `clip-a 0.5` |
| `{"id": "7", "ref": "你好"}` | `7.txt` | `7 0.5` |
| `{"key": 7, "ref": "你好"}` | `007.txt` | `007 0.5` |

Strings keep their leading zeros. Integers are padded to at least three digits.
When both fields exist, an integer `id` takes precedence. For a string `id`, the explicit `key` names the transcript.

Check `files=` before comparing systems. With partial coverage the scorer prints a
warning to stderr and scores only the matches. A missing transcript is different
from an empty transcript. An empty file counts every reference character as a
deletion. Duplicate stems, zero matches and zero reference characters make the
command exit with an error. A genuine exact match still reports `0.00%`.

## Producing hypotheses

Choose **one** command per clip. Set `k` to the WAV path without the extension,
for example `k="voice note"`. Each command writes the transcript to `"$k.txt"`.
Use a separate output directory per system to avoid overwriting earlier results.

SenseVoice and Paraformer print text by default with the released GGUF models.
Only use `--ids` if you need raw token IDs for a separate decoder.

```bash
build/bin/llama-funasr-sensevoice -m sensevoice-small.gguf -a "$k.wav" > "$k.txt"
build/bin/llama-funasr-paraformer -m paraformer.gguf -a "$k.wav" > "$k.txt"
build/bin/llama-funasr-cli --enc funasr-encoder.gguf -m qwen3-0.6b-q8_0.gguf -a "$k.wav" --chunk 15 > "$k.txt"
```
Compute time is on each tool's stderr (`encode … s` / `enc … dec … s`).

whisper.cpp, per clip (forced Chinese, no timestamps):
```bash
whisper-cli -m models/ggml-<size>.bin -l zh -nt -t 8 "$k.wav" > "$k.txt"   # 2>stderr has "total time"/"load time"
```
RTF compute time = `(total − load) ms`.

## Notes
- Run all systems with the **same thread count** (here `-t 8` / 8 threads) for a fair RTF.
- Whisper does its own internal 30 s windowing; the FunASR segmentation口径 is documented
  in `BENCHMARKS.md` (see the methodology/caveats sections).
