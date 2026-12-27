# Fun-ASR-Nano with Transformers

[简体中文](./transformers_native_zh.md) | English

Transcribe Chinese, English and Japanese with `AutoProcessor` and
`AutoModelForSpeechSeq2Seq`. **Use Transformers 5.17.0 or later for native Fun-ASR-Nano support.**
The transcription example needs no source checkout, FunASR toolkit or checkpoint-provided Python code.

[Try the Space](https://huggingface.co/spaces/FunAudioLLM/Fun-ASR-Nano) ·
[Open the notebook](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/colab/fun_asr_nano_transformers.ipynb) ·
[Runnable examples](https://github.com/QwenAudio/Fun-ASR/tree/main/examples/transformers) ·
[Fine-tune with ms-swift](#nano-ms-swift)

## Get your first transcript

Already have matching torch and torchaudio builds? Skip environment creation
and the CPU wheel step. Start with the Transformers command to keep compatible
packages. The native feature extractor uses `torchaudio.compliance.kaldi.fbank`,
so match the PyTorch release and hardware backend for both packages.

For a fresh Linux x86-64 **CPU** environment, run the full block. Keep this
environment separate from production FunASR or vLLM services.

```bash
python3.12 -m venv .venv-funasr-native
. .venv-funasr-native/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
python -m pip install "transformers>=5.17.0" numpy librosa soundfile
python -m pip check
```

Run this Python example. It downloads about 1.66 GB of model weights on first
use and transcribes a short, pinned official English sample. CPU float32 is
explicit; no GPU is needed for this example.

<!-- native-example: transcribe -->
```python
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

torch.set_num_threads(4)
model_id = "FunAudioLLM/Fun-ASR-Nano-2512-hf"
revision = "d93b302ee7fd505e1b3576120fc142fc6f7820e1"
audio = "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/resolve/272c57b82523ada6fd87095e955f8e29100979ab/example/en.mp3"

processor = AutoProcessor.from_pretrained(
    model_id, revision=revision, trust_remote_code=False, token=False
)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, revision=revision, trust_remote_code=False, token=False,
    dtype=torch.float32,
).to("cpu").eval()
inputs = processor.apply_transcription_request(
    audio=audio, language="en",
    processor_kwargs={
        "return_tensors": "pt",
        "audio_kwargs": {"sampling_rate": 16000},
        "text_kwargs": {"padding": True},
    },
)
with torch.inference_mode():
    generated = model.generate(**inputs, max_new_tokens=128, do_sample=False)
new_tokens = generated[:, inputs.input_ids.shape[1]:]
print(processor.batch_decode(new_tokens, skip_special_tokens=True)[0])
```

The model returns the prompt and generated tokens together. Remove the full
input tensor width before decoding. For this sample, the observed raw output
was: “The tribal chieftain called for the boy, and presented him with fifty
pieces of gold.” This is a functional example, not a quality guarantee.

## Your files, keywords and batches

The [command-line example](https://github.com/QwenAudio/Fun-ASR/tree/main/examples/transformers)
adds explicit input validation, sample-rate conversion and completion checks.
Clone the **QwenAudio/Fun-ASR code repository** (not an HF weights repository),
install the [independent native requirements](https://github.com/QwenAudio/Fun-ASR/tree/main/examples/transformers),
and run these commands from its root directory:

```bash
python examples/transformers/transcribe.py recording.wav --language zh --keywords 开放时间
python examples/transformers/transcribe.py chinese.wav english.wav --language zh en
```

It averages multichannel audio to mono and resamples to 16 kHz with `soxr_hq`;
it never overwrites the original file. It accepts 1-4 files with at most
60 seconds of total audio. Longer recordings, empty input and non-finite samples
are rejected, not silently trimmed.

For your own application, pass a waveform, local path or supported URL to
`processor.apply_transcription_request`. A raw waveform must have its true
sample rate; do not label 48 kHz samples as 16 kHz. Use `language="zh"`,
`"en"` or `"ja"`. For a batch, use an audio list, matching language list and
`text_kwargs={"padding": True}`. Preserve input order when decoding.

`keywords` supplies vocabulary hints and `prompt` supplies context. They are
not enforced vocabulary and are not the toolkit's `hotword` parameter. In our
Chinese sample, adding `开放时间` did not correct the raw output `开饭时间`.
Use representative recordings and human references to assess quality.

The short example bounds generation at 128 new tokens. Missing EOS can indicate
truncation; increasing the limit does not prove coverage of a long recording.
The CLI reports `reached_eos` and exits unsuccessfully for missing EOS or empty
text. EOS itself is not proof that all words were recognized.

## Run the CLI on CUDA

Follow the [isolated CUDA installation](https://github.com/QwenAudio/Fun-ASR/tree/main/examples/transformers#cuda-an-isolated-tested-recipe),
including its separate `requirements-gpu.txt`, before running this from the
QwenAudio/Fun-ASR code repository with your local audio files:

```bash
python examples/transformers/transcribe.py chinese.wav english.wav --language zh en --device cuda --dtype bfloat16
```

On **2026-09-10**, Linux/Python 3.12, H100 80 GB, driver **550.127.08**,
torch/torchaudio **2.11.0+cu128** and Transformers **5.17.0** passed eight
float32/BF16 English, Chinese, keyword and padded mixed-batch functional cases.
The updated CLI also passed GPU single-file/batch and default CPU regression.
These are not accuracy, minimum-VRAM or serving-capacity benchmarks; the Chinese
keyword error described above remains. Other GPUs and float16 were not tested.

No device flags still means CPU float32. Explicit CUDA fails when unavailable,
and BF16 requires device support; no silent CPU fallback. The model and inputs
move together without casting integer token IDs. Output records device and dtype.
An attention-dispatch warning was observed; successful inference does not verify
every component's kernel or imply Flash Attention performance. Hosted GPU
Space/Colab execution has not been verified by these local checks.

<a id="nano-ms-swift"></a>

## Fine-tune Nano on CPU with ms-swift

[Run the CPU notebook in Colab](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/ms_swift/quickstart.ipynb) to listen to two validation clips, compare transcripts and download the adapter. Select **Run all**. For private audio, train locally using the commands below.

Run the [LoRA example](https://github.com/QwenAudio/Fun-ASR/tree/main/examples/ms_swift) in a fresh Python 3.12 environment.

```bash
git clone https://github.com/QwenAudio/Fun-ASR.git
cd Fun-ASR
python -m pip install -r examples/ms_swift/requirements.txt
python examples/ms_swift/train.py --output ./nano-lora
```

The first run downloads `FunAudioLLM/Fun-ASR-Nano-2512-hf` from Hugging Face and four Chinese and English WAV clips from ModelScope.
The script runs two training steps on CPU by default. It saves the language model’s LoRA adapter and reloads it to transcribe audio.
Measure accuracy on a separate test set.

For [your own recordings](https://github.com/QwenAudio/Fun-ASR/blob/main/examples/ms_swift/README.md),
append `--train train.jsonl --validation val.jsonl` to the training command.
Each line pairs a path relative to the manifest with its transcript, for example `{"audio":"clips/001.wav","text":"hello"}`.
Use 16 kHz mono WAV clips lasting 0.1–30 seconds. Keep the training and validation recordings separate.

## From an example to a service

| Need | Checkpoint and interface |
| --- | --- |
| Native Transformers in Python | `FunAudioLLM/Fun-ASR-Nano-2512-hf`, `AutoProcessor` + `AutoModelForSpeechSeq2Seq` |
| FunASR pipelines and HTTP adapters | `FunAudioLLM/Fun-ASR-Nano-2512`, `funasr.AutoModel`; [deployment matrix](./deployment_matrix.md) |
| Native vLLM | `FunAudioLLM/Fun-ASR-Nano-2512-vllm`; [native vLLM guide](./vllm_official_native_validation.md) |
| C++ / edge | Converted GGUF files; [llama.cpp](../runtime/llama.cpp/README.md) |

These are different artifacts, not interchangeable model IDs. Native
Transformers support does not add an HTTP server, queue, streaming protocol,
word timestamps or speaker identities. This native export omits the CTC
timestamp branch. The base Nano checkpoint covers zh/en/ja and Chinese
dialects/accents; the **31-language MLT** checkpoint is separate.

For subtitles on a short recording, follow the [Nano local subtitle guide](https://github.com/QwenAudio/Fun-ASR/blob/main/examples/README.md#local-subtitles).
The Fun-ASR checkout uses the original `Fun-ASR-Nano-2512` with CTC weights
to write SRT, WebVTT or timed JSON on CPU. The `-hf` weights on this page
cannot supply that alignment.

For transcription with anonymous speakers and segment timestamps, see the
third-party OpenMOSS [MOSS guide](./moss_transcribe_diarize.md). For other tasks,
use the [Model Zoo](../model_zoo/readme.md). Validate GPU dtype, attention
backends, memory, concurrency and quality on the actual target hardware.

## Troubleshooting without loading weights

If loading fails, check the active interpreter, `transformers.__version__`,
the `-hf` model ID and model revision first. Version 5.16.1 lacks this model;
upgrade in the new environment, not an unrelated running service. The native
classes live in `transformers.models.fun_asr_nano`.

This optional synthetic-silence check downloads the processor, not model weights:

<!-- native-example: processor -->
```python
import numpy as np
from transformers import AutoProcessor

model_id = "FunAudioLLM/Fun-ASR-Nano-2512-hf"
revision = "d93b302ee7fd505e1b3576120fc142fc6f7820e1"
processor = AutoProcessor.from_pretrained(
    model_id, revision=revision, trust_remote_code=False, token=False
)
inputs = processor.apply_transcription_request(
    audio=np.zeros(16000, dtype=np.float32), language="en",
    processor_kwargs={
        "return_tensors": "pt",
        "audio_kwargs": {"sampling_rate": 16000},
    },
)
print({name: tuple(value.shape) for name, value in inputs.items()})
```

Reject empty recordings and batches before calling the processor. Synthetic
preprocessing success is **not an accuracy or capacity result**.

## Reproducibility and sources

Verified on **2026-09-09** using the actual released 5.17.0 wheel, Python 3.12.3,
matching torch/torchaudio 2.10.0+cpu, float32 and four Torch threads on an Intel
Xeon Platinum 8480+. Official English URL, Chinese waveform, Chinese keywords
and a padded Chinese/English batch all returned non-empty text and EOS before
128 tokens. These two short public samples do not establish CER/WER, GPU
compatibility or serving capacity.

The public native revision is
`d93b302ee7fd505e1b3576120fc142fc6f7820e1`; it resolves to
`FunAsrNanoForConditionalGeneration` with `trust_remote_code=False`.
`model.safetensors` is 1,659,773,320 bytes, SHA256
`1bbb6dcc5d8b75084a399d48c4d4b0f3aa1d3f09f2616ae40ed2c4fba03d89c9`.
Audio samples come from the original repository's
[fixed example directory](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/tree/272c57b82523ada6fd87095e955f8e29100979ab/example),
not an invented `-hf/example` path.

[PR #46180](https://github.com/huggingface/transformers/pull/46180) merged as
`fc501343edfccdc840eb8594a6cafa8185c2de53` before the stable package was
published. Earlier source-only instructions described that interval; new
installations should use the released package above.
See the [official 5.17.0 model documentation](https://huggingface.co/docs/transformers/v5.17.0/en/model_doc/fun_asr_nano)
and [native model card](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf).

Keep versions, input hashes and raw results with application evaluations.
Never attach private recordings or credentials to a public issue.
