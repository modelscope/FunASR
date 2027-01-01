# FunASR ONNX Runtime for Python

## Transcribe the SenseVoice sample on CPU

Run from the FunASR repository root in a fresh Python 3.12 environment.

```bash
python -m pip install funasr-onnx modelscope
python runtime/python/onnxruntime/demo_sencevoice_small.py
```

The demo downloads a 241 MB quantized graph and assembles the files in a temporary
directory. Allow another 241 MB for that copy. No PyTorch export is needed.

Look for `50 pieces of gold.` in the English transcript. Use `textnorm="withitn"`
for number formatting and punctuation with the installed wrapper. With
`textnorm="woitn"`, the same clip ends in `fifty pieces of gold`.

The wrapper in 0.4.13 and later also accepts `use_itn=True` when `textnorm` is omitted.
An explicit `textnorm` takes priority. When both options are omitted the wrapper
uses `woitn`. To mix settings within one batch, provide
one tag per recording in input order or a single tag for the entire batch.

The SenseVoice wrapper returns an empty string at the original position of a
recording with no complete feature frames. With 25 ms frames at 16 kHz this
means fewer than 400 samples. Include that recording when supplying per-file
language and text normalization tags.

## Install `funasr-onnx`

`funasr-onnx` is a separate distribution from `funasr`. Upgrading `funasr`
does not update the installed ONNX wrappers. Check their versions separately
with `python -m pip show funasr-onnx funasr`; use the source installation below
when a required wrapper fix is newer than the published PyPI package.

Version 0.4.14 supports NumPy 1.x and 2.x. For NumPy 2, use ONNX Runtime
1.19 or later. You can pass signed 16-bit PCM arrays directly to the audio
frontend. Normalized floating-point samples keep their original scale.

Version 0.4.13 handles empty final packets after streaming Paraformer has
already emitted the last feature. Offline FSMN-VAD now processes every frame
once, including recordings with 6,001 or 12,001 frames. If ONNX inference
fails on one recording, the wrapper logs its zero-based input index and
returns an empty list at that position, preserving the other results.
Check the warning log to distinguish inference errors from silence.

Version 0.4.12 distinguishes a missing export toolkit from a broken toolkit
import (#4059). For example, if the message names `omegaconf`, inspect that
dependency in the Python environment running the wrapper; reinstalling the
ONNX package does not address the named import failure.

This version also preserves a trailing `@@` word fragment and its timestamp,
keeps English `I` consistent between SentencePiece text and words, and fixes
repeated SenseVoice event markers: when three successive text segments have
the same event, its marker no longer reappears before the third segment.
These changes format existing model outputs; they do not change the weights.

Version 0.4.11 keeps timestamps independent of padded samples in a batch
(#3871), bounds Contextual/Seaco hotwords to the exported ten-character
embedding input and skips whitespace-only entries (#3882), and preserves
terminal abbreviations and their timestamps (#3869). These are wrapper and
postprocessing fixes, not model-weight updates or ASR accuracy claims.

Version 0.4.10 restores direct librosa decoding for non-WAV audio in offline
and streaming Paraformer, SenseVoice and offline VAD (#3865), without creating a WAV sidecar
or treating every non-WAV input as MP3. Codec support still depends on the
installed audio backend. This is a runtime loading fix, not a model-weight
or ASR accuracy update.

Version 0.4.9 keeps one result per input when offline VAD receives empty or sub-frame
audio, without invoking ONNX Runtime for zero-frame features (#3846). It also returns
an empty punctuation chunk while it preserves the streaming cache and avoids
tokenization and inference (#3847). These are CPU runtime-wrapper fixes, not a
model-weight or ASR accuracy update.

Version 0.4.8 makes the standalone CMVN reader accept blank lines and
raise a file-specific error for missing or truncated statistics (#3842).
Valid float64 statistics and shipped feature output are unchanged. This is
a CPU parser/package fix, not a model-weight or ASR accuracy update.

Version 0.4.7 includes the Contextual/Seaco Paraformer hotword batching fix
(#3838), including empty hotword-file handling. This is a runtime wrapper
fix, not a model-weight update or an ASR accuracy claim.

Version 0.4.6 fixes offline FSMN-VAD calls with multiple inputs so each
waveform is scored independently and returns one independent result per input.
Requested batch sizes remain accepted, while the effective model batch remains 1
(#3831).

Version 0.4.5 also fixes streaming Paraformer crashes on short packets that have
not produced a feature frame yet. Buffered audio and final cache flushing are
preserved (#3827).

Version 0.4.4 includes the streaming Paraformer zero-overlap cache and empty-final
result fixes, short/final VAD handling and stream-cache reset, and corrected
timestamp alignment and rich-transcription event handling. These are wrapper
and postprocessing fixes, not a model-weight update or an ASR accuracy claim.

### Install or update

For a first install, run `python -m pip install funasr-onnx`. To update an
existing installation for the fixes above, run this in the same environment.

```shell
python -m pip install -U funasr-onnx
```

For inference from a local directory containing the selected ONNX graph and
its matching config, frontend and tokenizer files, skip the export tools.
For example, offline Paraformer selects `model_quant.onnx` when
`quantize=True` and `model.onnx` otherwise. A directory containing only the
other graph takes the export path. A hub model ID may require a download.

Only when you need to export a supported model with the toolkit, install the
export tools in the same interpreter:

```shell
python -m pip install -U modelscope funasr
```

### Install from source

```shell
git clone https://github.com/modelscope/FunASR.git
cd FunASR/runtime/python/onnxruntime
python -m pip install -e ./
# For the users in China, you could install with the command:
# python -m pip install -e ./ -i https://mirror.sjtu.edu.cn/pypi/web/simple
```

## Inference with runtime

### AMD GPUs on Linux (experimental)

The Python wrappers that use `OrtInferSession` accept `device_id="hip:0"`.
The default `-1` still selects CPU and numeric GPU IDs still request CUDA.
Only the HIP path loads a native plugin. Use a trusted library.

For the FP32 check below, use Linux x86-64, Python 3.12, ROCm 10.2.0 and
[ROCm hip-ep built from source](https://github.com/ROCm/hip-ep/blob/26601bbe6274506e81887f3ee7eed9c803903473/docs/quick_start_linux.md)
at `26601bbe`. The plugin, its GPU kernel library for your architecture and
hipBLASLt must be loadable in the same environment. The process needs
access to `/dev/kfd` and the selected GPU's render node. The example uses
a Radeon PRO W7900D and a local export. It needs no server or network
connection at inference time.

Run from the repository root. Set the absolute library path and select
exactly one visible GPU before starting Python. The selected GPU is
device 0 inside the process.

```bash
python -m pip install ./runtime/python/onnxruntime 'onnxruntime==1.31.0' 'setuptools<81'
export FUNASR_HIP_EP=/opt/hip-ep/lib/libhipgpu.so
export HIP_VISIBLE_DEVICES=0
```

Supply a local FP32 SenseVoiceSmall directory containing `model.onnx`,
`config.yaml`, `am.mvn` and `chn_jpn_yue_eng_ko_spectok.bpe.model`, and two
different mono 16 kHz WAV files. This prints one tagged string per input
in order and checks the same batches on CPU.

```bash
python - /path/to/export short.wav long.wav <<'PY'
import sys
from pathlib import Path
from funasr_onnx import SenseVoiceSmall

directory, short, long = sys.argv[1:]
assert (Path(directory) / "model.onnx").is_file()
options = dict(batch_size=2, quantize=False, intra_op_num_threads=2)
cpu = SenseVoiceSmall(directory, device_id="-1", **options)
hip = SenseVoiceSmall(directory, device_id="hip:0", **options)
for paths in ([short], [long], [short, long], [long, short]):
    result = hip(paths, language="auto", textnorm="withitn")
    print(result)
    assert len(result) == len(paths)
    assert result == cpu(paths, language="auto", textnorm="withitn")
PY
```

HIP requires the entire ONNX graph to be assigned to
`AMDGPUExecutionProvider`. Setup or execution errors propagate to the
caller. Audio features and decoding still run on the host. One inference
call may run at a time per HIP session. Session creation can take over a
minute for SenseVoiceSmall.

Coverage depends on the export and plugin build. The checks cover FP32
SenseVoiceSmall and streaming FSMN-VAD. Dynamic batches can give incorrect
results with hip-ep v0.5.5. Offline Paraformer and dynamic INT8 SenseVoiceSmall
failed on the tested source build. Graph assignment alone does not establish
transcript accuracy. Compare the outputs with CPU on your own recordings.

### Speech Recognition

#### Paraformer

To transcribe one local WAV on CPU, start with an already exported **offline
Paraformer** model directory and a short recording you have permission to use.
Replace both quoted paths below. This example selects the unquantized graph;
it checks the files first so a typo cannot turn into a hub download or export.

```shell
python - "/absolute/path/to/paraformer" "/absolute/path/to/recording.wav" <<'PY'
from pathlib import Path
import sys

from funasr_onnx import Paraformer

model_dir, wav = (Path(arg).expanduser().resolve() for arg in sys.argv[1:])
for path in [model_dir / name for name in ("model.onnx", "config.yaml", "am.mvn", "tokens.json")] + [wav]:
    if not path.is_file():
        sys.exit(f"Missing local file: {path}")

model = Paraformer(str(model_dir), batch_size=1, device_id=-1, quantize=False)
rows = model([str(wav)])
if len(rows) != 1 or "preds" not in rows[0]:
    sys.exit("Expected one prediction for one input WAV")
# Standard exports return (text, words); timestamp exports return text here.
prediction = rows[0]["preds"]
text = prediction[0] if isinstance(prediction, tuple) else prediction
if not isinstance(text, str):
    sys.exit("Expected transcript text in the prediction")
print(text)
PY
```

Success means the wrapper returned one prediction for the recording; its text
depends on the audio and model. A missing-file message is an input error:
correct the path or supply the matching export, rather than retrying.
For a quantized export, check for `model_quant.onnx` instead of `model.onnx`
and set `quantize=True` in the constructor.

- `model_dir`: a hub model ID or a local export directory. Only the local-directory path is used above.
- `batch_size`: number of input recordings processed together (integer; default `1`), not a duration.
- `device_id`: `-1` (Default), infer on CPU. If you want to infer with GPU, set it to gpu_id (Please make sure that you have install the onnxruntime-gpu)
- `quantize`: `False` (Default), load the model of `model.onnx` in `model_dir`. If set `True`, load the model of `model_quant.onnx` in `model_dir`
- `intra_op_num_threads`: `4` (Default), sets the number of threads used for intraop parallelism on CPU

Input: wav formt file, support formats: `str, np.ndarray, List[str]`

Output: a list of result dictionaries, not a list of strings. For a standard
offline Paraformer graph, `preds` contains `(text, words)`. For a BiCIF graph
with timestamp outputs, `preds` is the text, and `timestamp` and `raw_tokens`
are separate fields. Empty text is possible; it is not proof that speech was
recognized.

### Voice Activity Detection

#### Detect speech in a sample recording

The [FSMN-VAD repository](https://huggingface.co/funasr/fsmn-vad-onnx)
includes a quantized CPU model and a 16 kHz WAV. Install the download client
and audio reader in the same environment as the wrapper.

```bash
python -m pip install funasr-onnx huggingface_hub soundfile
```

Run either example from the repository root. Both use the published graph
directly and print times in milliseconds.

```bash
python runtime/python/onnxruntime/demo_vad_offline.py
python runtime/python/onnxruntime/demo_vad_online.py
```

For a local recording, add `--audio recording.wav` (mono, 16 kHz). To run
without contacting the Hub, pass `--model-dir /path/to/fsmn-vad-onnx` as well.
That directory needs `model_quant.onnx`, `config.yaml` and `am.mvn`. If you
omit `--audio`, it also needs the sample `asr_example.wav`.

The offline demo first checks two seconds of digital silence. These should
return `[[]]`. On some x86-64 CPUs, older ONNX Runtime builds can return a
speech interval on silence or raise `ValueError: math domain error` during
quantized inference. In a CPU environment, run
`python -m pip install -U onnxruntime` and retry the same recording.

To embed the detector in a Python application, use the downloaded directory
returned by the Hub client.

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from funasr_onnx import Fsmn_vad

folder = snapshot_download(
    repo_id="funasr/fsmn-vad-onnx",
    allow_patterns=["model_quant.onnx", "config.yaml", "am.mvn", "asr_example.wav"],
)
wav_path = str(Path(folder) / "asr_example.wav")
detector = Fsmn_vad(folder, quantize=True)
print(detector(wav_path))
```

The sample returns `[[[610, 5530]]]` on CPU. The outer list follows the
input order. Each pair gives speech start and end times in milliseconds.
To process multiple recordings, pass a list of file paths.

#### Stream the same recording

Continue in the same Python session. Each 1,600-sample chunk represents
100 ms at 16 kHz. Pass a fresh state for each recording.

```python
import soundfile as sf
from funasr_onnx import Fsmn_vad_online

audio, rate = sf.read(wav_path, dtype="float32")
if rate != 16000 or audio.ndim != 1:
    raise ValueError("Use mono 16 kHz audio for this example.")
stream = Fsmn_vad_online(folder, quantize=True)
state = {"in_cache": []}
for start in range(0, len(audio), 1600):
    end = min(start + 1600, len(audio))
    state["is_final"] = end == len(audio)
    events = stream(audio_in=audio[start:end], param_dict=state)
    if events and events[0]:
        print(events[0])
```

See the [streaming VAD guide](https://www.funasr.com/en/docs/streaming-vad.html)
for more examples.

### Punctuation Restoration

#### CT-Transformer

```python
from funasr_onnx import CT_Transformer

model_dir = "damo/punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
model = CT_Transformer(model_dir)

text_in = "跨境河流是养育沿岸人民的生命之源长期以来为帮助下游地区防灾减灾中方技术人员在上游地区极为恶劣的自然条件下克服巨大困难甚至冒着生命危险向印方提供汛期水文资料处理紧急事件中方重视印方在跨境河流问题上的关切愿意进一步完善双方联合工作机制凡是中方能做的我们都会去做而且会做得更好我请印度朋友们放心中国在上游的任何开发利用都会经过科学规划和论证兼顾上下游的利益"
result = model(text_in)
print(result[0])
```

- `model_dir`: model_name in modelscope or local path downloaded from modelscope. If the local path is set, it should contain `model.onnx`, `config.yaml`, `am.mvn`
- `device_id`: `-1` (Default), infer on CPU. If you want to infer with GPU, set it to gpu_id (Please make sure that you have install the onnxruntime-gpu)
- `quantize`: `False` (Default), load the model of `model.onnx` in `model_dir`. If set `True`, load the model of `model_quant.onnx` in `model_dir`
- `intra_op_num_threads`: `4` (Default), sets the number of threads used for intraop parallelism on CPU

Input: `str`, raw text of asr result

Output: `List[str]`: recognition result

#### CT-Transformer-online

```python
from funasr_onnx import CT_Transformer_VadRealtime

model_dir = "damo/punc_ct-transformer_zh-cn-common-vad_realtime-vocab272727"
model = CT_Transformer_VadRealtime(model_dir)

text_in = "跨境河流是养育沿岸|人民的生命之源长期以来为帮助下游地区防灾减灾中方技术人员|在上游地区极为恶劣的自然条件下克服巨大困难甚至冒着生命危险|向印方提供汛期水文资料处理紧急事件中方重视印方在跨境河流问题上的关切|愿意进一步完善双方联合工作机制|凡是|中方能做的我们|都会去做而且会做得更好我请印度朋友们放心中国在上游的|任何开发利用都会经过科学|规划和论证兼顾上下游的利益"

vads = text_in.split("|")
rec_result_all=""
param_dict = {"cache": []}
for vad in vads:
    result = model(vad, param_dict=param_dict)
    rec_result_all += result[0]

print(rec_result_all)
```

- `model_dir`: model_name in modelscope or local path downloaded from modelscope. If the local path is set, it should contain `model.onnx`, `config.yaml`, `am.mvn`
- `device_id`: `-1` (Default), infer on CPU. If you want to infer with GPU, set it to gpu_id (Please make sure that you have install the onnxruntime-gpu)
- `quantize`: `False` (Default), load the model of `model.onnx` in `model_dir`. If set `True`, load the model of `model_quant.onnx` in `model_dir`
- `intra_op_num_threads`: `4` (Default), sets the number of threads used for intraop parallelism on CPU

Input: `str`, raw text of asr result

Output: `List[str]`: recognition result

## Performance benchmark

Please ref to [benchmark](https://github.com/modelscope/FunASR/blob/main/runtime/docs/benchmark_onnx.md)

## Acknowledge

1. This project is maintained by [FunASR community](https://github.com/modelscope/FunASR).
2. We partially refer [SWHL](https://github.com/RapidAI/RapidASR) for onnxruntime (only for paraformer model).

