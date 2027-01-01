# FunASR on llama.cpp / GGUF

Run FunASR models on the [llama.cpp](https://github.com/ggml-org/llama.cpp) / ggml
stack — **CPU, edge, a single binary, no Python at runtime, quantized weights**.
This is to FunASR what [whisper.cpp](https://github.com/ggml-org/whisper.cpp) is to
Whisper: it lets the models run where there is no GPU and no Python (laptops,
phones, edge boxes, embedded C/C++ apps), complementing the PyTorch / ONNX / vLLM
paths used for GPU serving.

**Linux and Apple silicon** · [Download script and sample](https://www.funasr.com/en/deploy/llama-cpp.html#cpu-starter) · [Setup and requirements](cpu-starter.md) · [中文说明](https://www.funasr.com/deploy/llama-cpp.html#cpu-starter)

With a source checkout, open this directory and run `bash transcribe.sh`.
To [build on an older system](cpu-starter.md#build-the-runtime-locally), use
`bash transcribe.sh --binary ./build/bin/llama-funasr-sensevoice` after compiling the target. The prebuilt path downloads and verifies about 264 MB on first use. Then use `bash transcribe.sh --offline --srt meeting.srt "my meeting.wav"`
to save new subtitles on your CPU.

**Offline subtitles on Windows 10/11 x64** · [Download ZIP, 246 MiB](https://github.com/modelscope/FunASR/releases/download/windows-subtitles-v1.0.0/FunASR-windows-x64.zip) · [SHA-256](https://github.com/modelscope/FunASR/releases/download/windows-subtitles-v1.0.0/SHA256SUMS) · [Setup and requirements](windows/)

Check the ZIP, extract it in full and open `FunASR.exe`. Drop in a WAV, MP3 or
FLAC and choose **Save SRT…**. The app includes SenseVoiceSmall Q8 and FSMN-VAD
and runs on CPU without Python.

## Models

| model | architecture | runtime | status |
|---|---|---|---|
| [Fun-ASR-Nano](fun-asr-nano/) | SenseVoice SAN-M encoder + adaptor + Qwen3-0.6B LLM | `llama-funasr-cli` | validated vs PyTorch |
| [SenseVoiceSmall](sensevoice/)  | SAN-M encoder + CTC | `llama-funasr-sensevoice` | CTC ids identical to PyTorch |
| [Paraformer](paraformer/)       | SAN-M encoder + CIF predictor + SAN-M decoder (non-autoregressive) | `llama-funasr-paraformer` | text identical to PyTorch |

All three share the same ggml SAN-M encoder / FSMN / attention primitives and the
same kaldi-compatible fbank front end (80-mel, LFR 7/6), so the C++ is consistent
across models.

## How it works

Each model's neural path is implemented as a ggml graph; the audio front end (kaldi
fbank) is plain C++. Weights are converted to GGUF (f32 or f16) with the per-model
`export_*_gguf.py` script. For Fun-ASR-Nano the LLM half is a standard Qwen3 GGUF
and the audio embeddings are injected into it via `llama_decode`'s embedding input
(the llava/mtmd mechanism). See each model's README for the architecture diagram,
build/convert/run quickstart, validation numbers, and gotchas.

## Download pre-built GGUF (fastest — no Python ML env)

Run these commands from `runtime/llama.cpp`. The default source requires the
Hugging Face CLI (`python -m pip install -U huggingface_hub`). By
default it downloads one practical quantized variant plus FSMN-VAD, rather than
every GGUF in the repository:

```bash
./download-funasr-model.sh sensevoice          # q8 (default) + FSMN-VAD
./download-funasr-model.sh paraformer          # q8 (default) + FSMN-VAD
./download-funasr-model.sh nano                 # encoder-f16 + q8_0 (default) + FSMN-VAD
./download-funasr-model.sh fsmn-vad             # FSMN-VAD only
```

Use the optional third argument to choose another variant. SenseVoice and
Paraformer support `q8`, `f16`, `f32`, or `all`; Nano supports `q8_0`, `q4km`,
`q5km`, or `all`. The optional second argument is the output directory:

```bash
./download-funasr-model.sh sensevoice funasr-gguf f16
./download-funasr-model.sh nano funasr-gguf q4km
./download-funasr-model.sh paraformer funasr-gguf all  # explicitly download every GGUF
```

### Download from ModelScope

For ModelScope, install the [ModelScope CLI](https://github.com/modelscope/modelscope)
with `python -m pip install -U modelscope` and add `--hub modelscope` before
the model name. This selects the same source for speech recognition and VAD.
The files available on each hub can differ. Use Q8 or F16 for SenseVoice and
Paraformer, and Q8_0 or Q4_K_M for Nano on ModelScope.

```bash
bash download-funasr-model.sh --hub modelscope sensevoice gguf
bash download-funasr-model.sh --hub modelscope paraformer gguf
bash download-funasr-model.sh --hub modelscope nano gguf
```

Pre-converted GGUF on Hugging Face: [SenseVoiceSmall-GGUF](https://huggingface.co/FunAudioLLM/SenseVoiceSmall-GGUF) · [Paraformer-GGUF](https://huggingface.co/FunAudioLLM/Paraformer-GGUF) · [Fun-ASR-Nano-GGUF](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF) · [fsmn-vad-GGUF](https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF). Or convert yourself with `convert-funasr-to-gguf.py`.

## Build (standalone, CI-friendly)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4    # all tools in build/bin/
```

## SRT subtitle output

Fun-ASR-Nano, SenseVoiceSmall, and Paraformer accept `--srt` and write standard
SRT entries to stdout. Use FSMN-VAD segmentation for speech-aligned timestamps;
Fun-ASR-Nano can also timestamp fixed windows selected with `--chunk`. Without
segmentation, SenseVoiceSmall and Paraformer emit one entry spanning the input.

```bash
./build/bin/llama-funasr-cli --enc encoder.gguf -m llm.gguf \
  --vad fsmn-vad.gguf -a audio.wav --srt > audio.srt
./build/bin/llama-funasr-sensevoice -m sensevoice-small.gguf \
  --vad fsmn-vad.gguf -a audio.wav --srt > audio.srt
./build/bin/llama-funasr-paraformer -m paraformer.gguf \
  --vad fsmn-vad.gguf -a audio.wav --srt > audio.srt
```

Progress and timing diagnostics remain on stderr, so redirecting stdout produces
a clean subtitle file. Normal text output is unchanged when `--srt` is omitted.

## Nano token timestamps

To find a phrase in a recording, use a build of `llama-funasr-cli` that lists
`--timestamps` in its usage. The v0.2.6 packages predate this option. For now,
use the [standalone build](#build-standalone-ci-friendly) above. From the
`runtime/llama.cpp` directory on Linux or macOS:

```bash
# Skip the first download if you already have the Nano encoder and Q8_0 decoder.
bash download-funasr-model.sh nano gguf
bash download-funasr-model.sh nano-ctc gguf
./build/bin/llama-funasr-cli --enc gguf/funasr-encoder-f16.gguf -m gguf/qwen3-0.6b-q8_0.gguf \
  --timestamps gguf/timestamps/funasr-ctc-f16.gguf -a tests/sample.wav > transcript.json
```

The second command downloads only the optional 77 MiB CTC file and checks
its SHA-256. To use ModelScope, insert `--hub modelscope` before `nano` and
`nano-ctc`. You can also download the file directly from
[Hugging Face](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/main/timestamps/funasr-ctc-f16.gguf)
or [ModelScope](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF/resolve/master/timestamps/funasr-ctc-f16.gguf).
When using an extracted CPU package with this option, run the binary in
the package directory and replace `tests/sample.wav` with your audio path.
Inference runs locally without a Python or CUDA dependency.

[Listen to the six-second sample](https://www.funasr.com/en/blog/speech-30-days/day-01.html).
In the JSON object, `text` contains the complete transcript and `timestamps`
contains entries such as `{"token":"滨","start_time":4.140,"end_time":4.200}`.
Join the tokens directly to recover the text. A token can include a space or
multiple characters. Times are seconds from the start of the original file.

For interviews, add `--vad gguf/fsmn-vad.gguf` to keep pauses on the timeline.
Alternatively, use `--chunk 30`. Each window must be 60 seconds or shorter.
Use token times as approximate positions on a 60 ms grid. To make readable
subtitle cues, use `--srt` in place of `--timestamps FILE`. Alignment failures
return a nonzero exit code without printing incomplete JSON.

使用 [ModelScope](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF)
下载时，已有 Nano 编码器和解码器只需执行
`bash download-funasr-model.sh --hub modelscope nano-ctc gguf`。
[听示例录音](https://www.funasr.com/blog/speech-30-days/day-01.html)，
对照 JSON 中“滨”的位置，约在第 4.14 秒。时间戳用来定位，字幕停留时间还需要结合上下文调整。

## Speaker diarization

The standalone llama.cpp / GGUF binaries do **not** currently implement CAM++
speaker embeddings or speaker clustering. `--vad` segments speech for long-audio
transcription, but it does not assign speaker labels.

For speaker-aware transcripts, use the Python `AutoModel` pipeline with
`spk_model="cam++"` (see the [FunASR quick start](../../README.md#quick-start)) or
the [Fun-ASR-Nano vLLM service](../../examples/industrial_data_pretraining/fun_asr_nano/serve_vllm.py),
which accepts `spk=true` and runs a separate speaker model. Keep using the
llama.cpp binaries when the requirement is self-contained ASR plus optional
FSMN-VAD without Python.

### Optional Windows CUDA backend for SenseVoiceSmall

The CPU release ZIPs are portable packages. Tagged releases publish separate
SenseVoiceSmall CUDA packages: `funasr-llamacpp-windows-x64-cuda.zip` targets
CUDA architecture 86, while `funasr-llamacpp-windows-x64-cuda-blackwell.zip`
targets CUDA architecture 120 (`sm_120`) for RTX 50 / Blackwell GPUs. Select the
matching archive, then enable the backend at runtime:

```bash
# From the extracted windows-x64-cuda package:
./llama-funasr-sensevoice \
  -m sensevoice-small-q8.gguf --vad fsmn-vad.gguf -a sample.wav --backend cuda
```

The Blackwell package uses the same command from its extracted directory. Build
from source to target other GPU architectures or to reproduce the architecture
120 build locally:

```bash
cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-cuda -j --target llama-funasr-sensevoice
./build-cuda/bin/llama-funasr-sensevoice \
  -m sensevoice-small-f16.gguf -a sample.wav --backend cuda
```

Use the matching `CMAKE_CUDA_ARCHITECTURES` value for your GPU. A successful
release workflow build verifies architecture 120 code generation and ZIP
integrity; it does not prove execution on physical Blackwell hardware. Keep
hardware-specific reports open until the matching archive is retested on the
reported GPU.

`--backend cpu` remains the default and is what the portable cross-platform
prebuilt binaries use. The CUDA ZIPs bundle `cublas64_13.dll` and
`cublasLt64_13.dll`, include the NVIDIA license, and link the MSVC runtime
statically, so running the package does not require a separate CUDA Toolkit or
Visual C++ redistributable installation. It still requires an NVIDIA driver
compatible with the CUDA Toolkit version configured by the release workflow. A
binary built without `-DGGML_CUDA=ON` exits with a clear message if
`--backend cuda` is requested.

### Optional Linux Vulkan backend for SenseVoiceSmall

Tagged releases also publish `funasr-llamacpp-linux-x64-vulkan.tar.gz` for
SenseVoiceSmall graph execution through ggml's Vulkan backend. This is useful on
Linux systems with AMD, Intel, NVIDIA, or integrated GPUs that expose a working
Vulkan driver/ICD. Download the `linux-x64-vulkan` asset, install your vendor GPU
driver, then select the backend at runtime:

```bash
# From the extracted linux-x64-vulkan package:
./llama-funasr-sensevoice \
  -m sensevoice-small-q8.gguf --vad fsmn-vad.gguf -a sample.wav --backend vulkan
```

Build from source when you need a local Vulkan SDK, distro-specific driver
stack, or to validate a device before release packaging:

```bash
sudo apt-get install libvulkan-dev glslc spirv-headers vulkan-tools
vulkaninfo --summary
cmake -B build-vulkan -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build-vulkan -j --target llama-funasr-sensevoice
./build-vulkan/bin/llama-funasr-sensevoice \
  -m sensevoice-small-f16.gguf -a sample.wav --backend vulkan
```

`--backend cpu` remains the default and is what the portable cross-platform
prebuilt binaries use. A binary built without `-DGGML_VULKAN=ON` exits with a
clear message if `--backend vulkan` is requested. Vulkan performance and device
availability depend on the installed GPU driver/ICD rather than on CUDA compute
capability.

### Optional Windows Vulkan backend for SenseVoiceSmall

Tagged releases publish `funasr-llamacpp-windows-x64-vulkan.zip` for the same
SenseVoiceSmall Vulkan graph execution on Windows. The prebuilt package does not
require the Vulkan SDK. It does require a current AMD, Intel, or NVIDIA graphics
driver that provides a working Vulkan loader and device:

```powershell
# From the extracted windows-x64-vulkan package:
vulkaninfo --summary  # Optional driver check when vulkaninfo is installed.
.\llama-funasr-sensevoice.exe `
  -m sensevoice-small-q8.gguf --vad fsmn-vad.gguf -a sample.wav --backend vulkan
```

If the command reports that no Vulkan device is available, update the vendor GPU
driver first. The package intentionally relies on the system `vulkan-1.dll`
installed by that driver instead of shipping an SDK copy.

For access violations such as Windows exit code `-1073741819` (`0xC0000005`),
capture stderr and report the last completed boundary. Runtime v0.2.3 flushes
each boundary immediately, so the next missing line identifies the failing stage:

| Last completed boundary | Next stage to investigate |
| --- | --- |
| no `initializing vulkan backend ...` | device enumeration or selection |
| `initializing ...` | `ggml_backend_dev_init()` or the driver below it |
| `initialized ...; resolving buffer type` | default buffer-type resolution |
| `vulkan backend ready ...` | model metadata loading |
| `[sensevoice] model ready ...` | audio loading or feature extraction |
| `[sensevoice] audio ready ...` | VAD, when `--vad` is enabled |
| `[sensevoice] VAD ready ...` | graph construction |
| `[sensevoice] graph built` | graph allocation |
| `[sensevoice] graph allocated` | backend compute submission |
| `[sensevoice] compute starting` | Vulkan compute or the GPU driver |
| `[sensevoice] compute complete: status=0` | output transfer or CTC decoding |

Include the GPU model, driver version, complete command, and all stderr lines in
the issue. These boundaries diagnose the failure location; they do not by
themselves claim that a driver- or hardware-specific access violation is fixed.

To build on Windows, install the
[LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows) with `glslc`,
open a Developer PowerShell where `VULKAN_SDK` is set, and install the
`SPIRV-Headers` CMake package expected by the pinned llama.cpp revision:

```powershell
glslc --version
git clone https://github.com/KhronosGroup/SPIRV-Headers.git
git -C SPIRV-Headers checkout 09913f088a1197aba4aefd300a876b2ebbaa3391
cmake -S SPIRV-Headers -B SPIRV-Headers-build `
  -DSPIRV_HEADERS_ENABLE_INSTALL=ON -DSPIRV_HEADERS_ENABLE_TESTS=OFF `
  -DCMAKE_INSTALL_PREFIX="$PWD/SPIRV-Headers-install"
cmake --install SPIRV-Headers-build --config Release
$env:CMAKE_PREFIX_PATH = "$PWD/SPIRV-Headers-install"

cmake -B build-vulkan -A x64 -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build-vulkan --config Release --target llama-funasr-sensevoice
.\build-vulkan\bin\Release\llama-funasr-sensevoice.exe `
  -m sensevoice-small-f16.gguf -a sample.wav --backend vulkan
```

`--backend cpu` remains the default. The Windows Vulkan package currently
accelerates SenseVoiceSmall only, matching the Linux Vulkan package.

#### AMD Windows troubleshooting

Recent AMD drivers can report `VK_ERROR_DEVICE_LOST` or terminate the process
when a graph submission exceeds the driver's timeout. The pinned ggml revision
reduces submission sizes on smaller AMD GPUs and fixes the batching threshold.
To force smaller submissions or collect the last submitted tensors for a bug
report, run from PowerShell with:

```powershell
$env:GGML_VK_MAX_NODES_PER_SUBMIT = "16"
$env:GGML_VK_SERIALIZE_SUBMISSIONS = "1"
.\llama-funasr-sensevoice.exe `
  -m sensevoice-small-f16.gguf --vad fsmn-vad.gguf -a sample.wav --backend vulkan
```

Try `8` or `1` if `16` still triggers a driver timeout. Include the complete
stderr output, GPU model, and driver version when reporting a failure. Remove
the variables after diagnosis because serial submissions can reduce throughput.
Use `--backend cpu` as the reliable fallback on affected driver/device pairs.
The current SenseVoiceSmall graph does not create a flash-attention operation,
so a `--no-flash-attn` switch would not change this execution path.

## Build (shared)

To embed the examples in an existing llama.cpp checkout, match the revision
in [CMakeLists.txt](CMakeLists.txt) first. The sampler API changes between
revisions. For example, from `runtime/llama.cpp` with a fresh checkout:

```bash
git clone https://github.com/ggml-org/llama.cpp
revision=$(awk '/^[[:space:]]*GIT_TAG/ {sub(/\)/, "", $2); print $2}' CMakeLists.txt)
git -C llama.cpp checkout "$revision"
cp -r funasr-common fun-asr-nano/funasr-cli llama.cpp/examples/
echo 'add_subdirectory(funasr-cli)' >> llama.cpp/examples/CMakeLists.txt
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama-funasr-cli -j 4
```

For the other models, use the [SenseVoice](sensevoice/README.md#quickstart)
or [Paraformer](paraformer/README.md#quickstart) standalone build. The
standalone build also provides `llama-funasr-vad`. Pass
`--vad gguf/fsmn-vad.gguf` to any of the three tools to split long recordings.

## Lightweight HTTP server

For the [Linux and Apple silicon starter](cpu-starter.md), run
`bash transcribe.sh --serve` in the extracted folder. Use
`http://127.0.0.1:8000/v1` and model `sensevoice`. This reuses the verified
Q8 weights. The manual setup below lets you choose a different binary or model.

Serve a single SenseVoiceSmall or Paraformer model at `POST /v1/audio/transcriptions`.
The wrapper uses the Python 3 standard library. In a source checkout, open
`runtime/llama.cpp`, [build the binaries](#build-standalone-ci-friendly) and
download the weights with `./download-funasr-model.sh sensevoice`.

```bash
python3 server/funasr_gguf_server.py \
  --host 127.0.0.1 --port 8000 \
  --binary ./build/bin/llama-funasr-sensevoice \
  --model ./funasr-gguf/sensevoice-small-q8.gguf \
  --vad ./funasr-gguf/fsmn-vad.gguf
```

If you extracted a v0.2.6 CPU archive, set `--binary` to the executable in
that folder. Use the server script and sample from the source checkout.
For weights downloaded with `transcribe.sh`, replace `./funasr-gguf/` with
`./funasr-cache/` in both paths.

In a second terminal, open the same source directory. Discover the model,
then transcribe a WAV, MP3 or FLAC.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@tests/sample.wav -F model=funasr-gguf
```

The default response is JSON, for example `{"text": "我想问我在滨海新区有房。"}`.
Add `-F response_format=text` for plain text or `-F response_format=srt` for the
binary's native subtitles. With `--vad`, the subtitle times follow detected
speech and silence produces no cues. Without it, one cue spans the recording.

Subtitle clients that request `response_format=verbose_json` receive `text`
and a `segments` array. Each segment has a zero-based `id`, `start` and `end`
in seconds, and `text`. The server reads the binary's native SRT output
in a single pass. Use `--vad` for pauses. The response contains no word-level
timing, even when a client requests both word and segment times.
Silence with no cues returns `{"text":"","segments":[]}`.

Use `http://127.0.0.1:8000/v1` as the client base URL. `--model-id sensevoice`
changes the name listed by `GET /v1/models`. The POST endpoint still accepts
existing aliases and always uses the configured weights.

For a matching SenseVoice build, choose `--backend cuda` or `--backend vulkan`.
Pass additional flags with a repeated option such as `--extra-arg=--keep-tags`.
This wrapper starts one subprocess per request. For sustained traffic, use the
Python `funasr-server` service or build a dedicated native server.

## Validation

Each model was validated against the FunASR PyTorch reference (encoder cosine ≈ 1.0;
SenseVoice CTC token ids identical; Paraformer text identical; Fun-ASR-Nano aggregate
CER matches PyTorch within 0.02% under identical conditions). See per-model READMEs.

## Status / notes
- Any audio in (wav/mp3/flac, any rate/channels) via the bundled miniaudio loader.
- **Built-in FSMN-VAD (`--vad fsmn-vad.gguf`)** segments long audio inside the binary
  (native ggml, no Python front end); all three tools support it. Bare-binary full-184
  micro-CER: SenseVoice **8.01** / Paraformer **9.85** / Fun-ASR-Nano **8.30** (see
  [BENCHMARKS.md](BENCHMARKS.md)). `--chunk` fixed-window remains a simpler fallback.
- This adds a new `runtime/llama.cpp/` directory only; no existing code is modified.

## Further reading

See [DESIGN.md](DESIGN.md) for the full system design — architecture, the shared SAN-M encoder, GGUF weight format, numerical-fidelity and validation methodology, design trade-offs, and gotchas.
