# Runtime Evaluation Tools

Run these commands from a FunASR checkout with the chosen runtime and its
dependencies available. Importing the scripts or using `--help` does not load a
runtime, audio, or model. ONNX and Torch backends are selected independently.

Use the checkout's runtime modules when evaluating a source change:

```sh
export PYTHONPATH="$PWD/runtime/python/onnxruntime:$PWD/runtime/python/libtorch${PYTHONPATH:+:$PYTHONPATH}"
python runtime/python/utils/test_rtf.py --model_dir /path/to/exported-model --wav_file wav.scp
python runtime/python/utils/test_rtf_gpu.py --model_dir /path/to/exported-model --wav_file wav.scp --device_id 0 --batch_size 8
python runtime/python/utils/test_cer.py --backend torch --model_dir /path/to/exported-model --wav_file wav.scp --output_dir transcripts
```

`wav.scp` contains an utterance ID followed by whitespace and an audio path.
Paths may contain spaces. Blank lines are ignored; empty or malformed lists
are rejected. Supply existing local exported models to avoid runtime download
or export behavior. Torch uses `model.torchscript`; ONNX uses `model.onnx`.
The corresponding quantized names are selected with `--quantize true`.

The serial RTF and transcript tools default to CPU (`--device_id -1`). The
batched GPU tool defaults to CUDA device 0 and rejects negative device IDs.
It requires CUDA-capable Torch or ONNX Runtime, with compatible CUDA/cuDNN
libraries. Missing ONNX CUDA providers cause an error instead of a CPU timing
being reported as a GPU benchmark. ONNX may still place supported graph
operations on CPU; provider availability alone is not proof that every node
runs on CUDA. Use runtime profiling when auditing actual kernel placement.

RTF is elapsed wall time divided by actual input audio duration. There is an
untimed audio-duration prepass and, by default, 30 warmups on the first audio
file (`--warmup 0` disables warmups). Timed model calls include file loading,
frontend, inference and decoding; Torch CUDA is synchronized around timing.
The serial tool invokes each file separately. The GPU tool passes the list to
the backend, whose `--batch_size` controls batching. These numbers are not
model-only kernel timings and depend on cache state and hardware.

The transcript tool writes UTF-8 `text` and space-delimited `token` files. It
does not compute CER/WER or alter references. A missing inference result is an
error, not a successful empty transcript or benchmark.

Offline regression tests use small synthetic graphs and generated audio:

```sh
python -m pytest tests/test_runtime_eval_cli.py tests/test_runtime_eval_native.py
FUNASR_TEST_DEVICE=0 python -m pytest tests/test_runtime_eval_native.py
```

Native tests require Torch, ONNX, ONNX Runtime and the runtimes' audio/tokenizer
dependencies. They test device and CLI mechanics, not pretrained ASR accuracy.

## Score transcripts

Try the [local WER and CER calculator](https://www.funasr.com/en/benchmarks.html#score)
([中文](https://www.funasr.com/benchmarks.html#score)) for short samples.
Select **Match utterance IDs** to paste rows from `transcripts/text` and the
matching references. Each row starts with a unique, case-sensitive recording
ID. The score sums edits across recordings and divides by the total number of
reference words or characters.

For batch scoring, run the following examples from the repository root with
NumPy installed. Neither command needs a model. Use a fresh directory for the
example files.

### Word error rate

```sh
work=$(mktemp -d "${TMPDIR:-/tmp}/funasr-score.XXXXXX")
printf 'a Please send the draft today\nb Thank you\n' > "$work/ref"
printf 'b Thank you\na Please send a draft today\n' > "$work/hyp"
python runtime/python/utils/compute_wer.py "$work/ref" "$work/hyp" "$work/words.report"
tail -n 3 "$work/words.report"
```

One substitution across seven reference words gives **14.29% WER**.
The scorer splits on whitespace, lowercases words and keeps punctuation.
Replace the first two input paths with your reference file and
`transcripts/text`, both saved as UTF-8. Use the same text normalization on
both sides.

### Character error rate

For Chinese text without word boundaries, split both inputs into characters
first. The example uses the same temporary directory.

```sh
printf 'a 请明天发给我\n' > "$work/ref.zh"
printf 'a 请明天发我\n' > "$work/hyp.zh"
python runtime/python/utils/proce_text.py "$work/ref.zh" "$work/ref.chars"
python runtime/python/utils/proce_text.py "$work/hyp.zh" "$work/hyp.chars"
python runtime/python/utils/compute_wer.py "$work/ref.chars" "$work/hyp.chars" "$work/chars.report"
tail -n 3 "$work/chars.report"
```

The report labels the rate `%WER` even with character input. Here one deletion
across six reference characters gives **16.67% CER**. The preprocessing script
also strips `<s>`, `</s>`, `<unk>` and `@`. The browser keeps those characters.
Normalize such inputs before comparing results.

**Check coverage before comparing models.** The command-line scorer evaluates
only matching IDs. A missing hypothesis is reported separately and excluded
from the denominator. Extra hypothesis IDs are skipped and a repeated ID
overwrites the earlier row. The browser checks for these mismatches. For a
recording that produced no words, keep a line containing only its ID in the
hypothesis file so every reference word counts as a deletion.
