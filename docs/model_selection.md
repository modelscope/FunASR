# FunASR Model Selection Guide

## Fast default path

**Listen before installing.** [Compare three transcripts of the same 5.55 seconds of Mandarin](https://www.funasr.com/en/models.html#compare-asr) without downloading a model. To try your own short recording, [run SenseVoice in your browser](https://www.funasr.com/tools/sensevoice/). The first transcription downloads about 256 MB of model and runtime files. Your audio stays on your device.

**Run one model on CPU.** [Download the code and the same recording](https://www.funasr.com/assets/downloads/compare-asr.zip). Extract the ZIP and open a terminal in the `compare-asr` folder containing `compare_asr.py` and `sample.wav`.

Activate a fresh Python environment. On Linux or Windows, install the CPU builds of PyTorch and TorchAudio together. Skip this step if you already have matching builds. On macOS, use `python -m pip install torch torchaudio` instead.

```bash
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Install FunASR and transcribe the sample. This first run downloads only SenseVoiceSmall.

```bash
python -m pip install funasr
python compare_asr.py --model sensevoice
```

Look for the Chinese language tag `<|zh|>` and “语音识别模型” in the `text` field. For Mandarin character timestamps, replace `sensevoice` with `paraformer` and check `timestamp_ms`. To compare the final punctuated text, use `nano`. Each new model downloads its own weights on first use.

## Transformers-first Nano evaluation

For Chinese, English and Japanese transcription through Hugging Face APIs, start with [native Transformers 5.17.0 or later](./transformers_native.md), the official `FunAudioLLM/Fun-ASR-Nano-2512-hf` checkpoint and the CPU example. The toolkit and service paths below remain separate; the native export does not add timestamps, speakers or an HTTP endpoint.

## Evaluate your own recording

Save your recording as `meeting.wav` or replace the path in the examples below. To evaluate Chinese, English, Japanese or Chinese dialects and regional accents on a GPU, try **Fun-ASR-Nano** (SenseVoice encoder + Qwen3 decoder) with a CUDA build of PyTorch.

```python
from funasr import AutoModel

model = AutoModel(model="FunAudioLLM/Fun-ASR-Nano-2512", device="cuda")
result = model.generate(input="meeting.wav")
print(result[0]["text"])
```

For speaker labels on meeting segments, run **SenseVoice-Small** on CPU with separate voice activity detection and speaker models.

```python
from funasr import AutoModel

model = AutoModel(
    model="iic/SenseVoiceSmall",
    vad_model="fsmn-vad",
    spk_model="cam++",
    spk_mode="vad_segment",
    device="cpu",
)
result = model.generate(input="meeting.wav")
print(result[0].get("sentence_info", []))
```

SenseVoice produces transcription and rich tags. `fsmn-vad` locates speech;
`cam++` produces speaker embeddings, which the pipeline clusters into anonymous
labels within a recording. These labels do not identify registered people and
are not stable identities across recordings.

Switch to Paraformer when your workload is Mandarin-only and you want character-level timestamps or hotwords.

## Decision table

| Need | Start with | Why | Next doc |
|---|---|---|---|
| Answer a predefined question about a clip | Qwen-Audio-Jev-Tiny or Jev | Returns a choice, binary judgment or rubric score | [Deploy Jev-Tiny on CPU](https://www.funasr.com/en/deploy/qwen-audio-jev.html) · [Single request with the local SDK](../examples/qwen_audio_jev/README.md) · [Batch requests with vLLM](../examples/qwen_audio_jev/README.md#jev-vllm) |
| Fast multilingual private transcription | SenseVoice-Small | Strong default with ASR, emotion tags, audio event tags, and CPU viability. | [README quick start](../README.md#quick-start) |
| Mandarin production ASR | Paraformer-Large | Mature Chinese ASR path with VAD and punctuation. | [Tutorial](./tutorial/README.md) |
| English-only route in the OpenAI API example | `paraformer-en` alias | Smaller English route for API compatibility checks. | [OpenAI API example](../examples/openai_api/) |
| LLM-based ASR or Chinese/English/Japanese + dialect experiments | Fun-ASR-Nano | Evaluate the Python path first; split-engine and native vLLM use different loading contracts. | [Choose a vLLM path](#vllm-checkpoint-paths) |
| Offline long-form ASR with anonymous diarization | MOSS-Transcribe-Diarize | One offline request returns transcription, timestamps, and per-recording anonymous speaker labels; it does not identify known people and needs no external VAD or speaker model. | [MOSS deployment guide](./moss_transcribe_diarize.md) |
| Live captions or call-center streams | Runtime WebSocket service | Designed for long-lived streaming sessions and partial results. | [Runtime service docs](../runtime/readme.md) |
| Batch archive processing | SenseVoice-Small or Paraformer-Large | Stable offline transcription path; caller owns manifests, retries, and logs. | [Batch ASR example](../examples/batch_asr_improved.py) |
| Migration from Whisper/cloud ASR | SenseVoice-Small first, then benchmark alternatives | Gives a strong baseline before deeper model-specific tuning. | [Migration guide](./migration_from_whisper.md) |

## OpenAI-compatible API aliases

The `examples/openai_api` server exposes short aliases so application teams do not need to know model repository IDs:

- **`sensevoice`** uses `iic/SenseVoiceSmall` for multilingual HTTP transcription on CPU/GPU. Returned text has rich tags removed.
- **`paraformer`** uses `paraformer-zh` with VAD and punctuation for a Mandarin-oriented route.
- **`paraformer-en`** uses `paraformer-en` with VAD for English transcription in OpenAI-style clients.
- **`fun-asr-nano`** uses `FunAudioLLM/Fun-ASR-Nano-2512` for evaluating Chinese, English, Japanese, and Chinese dialect/accent coverage. Select a compatible runtime when evaluating vLLM acceleration.
- **`moss-transcribe-diarize`** uses the third-party `OpenMOSS-Team/MOSS-Transcribe-Diarize` model for offline transcription and anonymous per-recording speaker labels. Prepare its separate dependencies and reviewed remote code using the [MOSS guide](./moss_transcribe_diarize.md); request `verbose_json` for structured segments. It does not require an external VAD/speaker model and does not identify known people.

These aliases describe [the example server](../examples/openai_api/server.py),
which loads `AutoModel`. They do not configure native vLLM or automatically select
`AutoModelVLLM`. The packaged `funasr-server` has a separate loader and backend
selection; do not copy an alias or a performance result between services without
checking the corresponding [HTTP guide](../examples/openai_api/README.md).

The example HTTP service cleans both top-level `text` and segment `text` in
`verbose_json`; that format does not restore emotion/event tags. If you need
the original tags, use the Python SDK and preserve the returned `text` before
display postprocessing. See the [raw-tag recipe](./speaker_emotion.md).

For Ascend NPU deployments, treat `fun-asr-nano` separately from SenseVoice / Paraformer. Earlier 310P3 smoke runs of the PyTorch `AutoModel` path were much slower than CPU and `vllm_ascend 0.9.2rc1` hit Qwen3 rotary / `TransData` failures; a newer Ascend `910B4-1` + CANN `9.3.0-beta.1` + `torch_npu 2.10.0.post7` / `vllm_ascend` run verified both `AutoModel` (`fp32`/`bf16`) and `AutoModelVLLM` (`bf16`/`fp16`, with `spawn` default; `dtype="fp32"` fails in `aclnnScatterPaKvCache`). See [docs/ascend_npu.md](./ascend_npu.md) for the exact scope. Ascend NPU remains contributor-verified rather than an official blanket production runtime; use CUDA/vLLM, standard PyTorch CPU/GPU, or GGUF runtime unless you are validating your specific Ascend stack.

Check the live service before wiring clients:

```bash
curl http://localhost:8000/v1/models
python examples/openai_api/smoke_test.py --base-url http://localhost:8000 --model sensevoice
```

For SDK, JavaScript, workflow, Postman, OpenAPI, Docker, and Kubernetes paths, start from the [OpenAI API example](../examples/openai_api/).

## Runtime choice by workload

| Workload | Runtime path | Notes |
|---|---|---|
| Notebook or one-off evaluation | Python `AutoModel` | Shortest path for install, model download, and output-shape checks. |
| Internal HTTP service | OpenAI-compatible API | Reuse OpenAI-style clients, Dify, n8n, LangChain, AutoGen, and HTTP nodes. |
| Repeatable local container demo | Docker Compose API | CPU-first smoke test; adapt the image before using CUDA. |
| Internal cluster service | Kubernetes API template | Private `ClusterIP`, persistent model cache, `/health` probes, and port-forward smoke test. |
| Live audio | Runtime WebSocket service | Validate chunk size, VAD, endpointing, reconnects, and client backpressure with real audio. |
| LLM-based ASR throughput | Choose split-engine or native vLLM below | Match the checkpoint, loading API and tested environment; this is not a Paraformer backend. |

See the [deployment matrix](./deployment_matrix.md) when you are choosing between these paths.

<a id="vllm-checkpoint-paths"></a>

## Choose the vLLM Checkpoint and Interface

| Path | Checkpoint and interface | Read next |
| --- | --- | --- |
| FunASR split-engine | Base `FunAudioLLM/Fun-ASR-Nano-2512` assets through `AutoModelVLLM`; FunASR handles the audio side and vLLM the decoder. | [Split-engine preparation and limits](./vllm_guide.md) |
| Official native vLLM | Converted `FunAudioLLM/Fun-ASR-Nano-2512-vllm` snapshot through vLLM's native model implementation and `/v1/audio/transcriptions`. Not an `AutoModelVLLM` load. | [Official functional validation](./vllm_official_native_validation.md) |
| Historical community native vLLM | Community `allendou/Fun-ASR-Nano-2512-vllm`, tested on 2026-08-13. Its timings belong to that checkpoint and environment. | [Historical community record](./vllm_native_funasr_validation.md) |

The official record pins a model revision and an existing environment; it is not
a clean-install recipe, a sustained-load benchmark, or proof of `/v1/realtime`
streaming. Do not reuse the historical community timings for the official model.
For MOSS, follow its own deployment guide: the Nano checkpoints and validation
above do not establish MOSS runtime compatibility. Choose model, checkpoint,
interface and environment together before testing your own workload.

## Benchmark before committing

Do not choose a model from a single clean demo file. Use a small representative set first:

- 20-50 audio files that cover short clips, long meetings, silence, noise, overlapping speakers, domain vocabulary, and target languages.
- Record model name, model revision, FunASR version, device, CPU/GPU type, CUDA/PyTorch version, runtime path, batch size, and whether warmup/model download time is excluded.
- Track quality with your normal WER/CER or human review process, not only transcript readability.
- Track latency, throughput, memory, failures, and upload size limits together.
- Keep at least one public sample for smoke tests and at least one private realistic sample for deployment validation.

For migration work, use the [migration benchmark example](../examples/migration/) and the [migration guide](./migration_from_whisper.md).

## Practical recommendations

- With a GPU, evaluate Fun-ASR-Nano for Chinese, English, Japanese, and Chinese dialects/accents. Include difficult audio, context and proper nouns in your own comparison. For the separate 31-language checkpoint, use Fun-ASR-MLT-Nano.
- On CPU, or for multilingual + emotion workloads, use SenseVoice-Small (fast non-autoregressive, CPU-viable).
- Use Paraformer when your production traffic is primarily Mandarin and you want timestamps or hotwords.
- For offline long recordings that need anonymous per-recording speaker labels in the same request, use MOSS-Transcribe-Diarize; it is not a realtime WebSocket or known-person identification path.
- Use the streaming runtime when partial results and long-lived connections matter more than a single final transcript.
- Keep model aliases stable in production runbooks so benchmark results and bug reports are reproducible.
- Open a [Deployment Help issue](https://github.com/modelscope/FunASR/issues/new?template=deployment_help.md) with model, device, command, logs, audio duration, and runtime path when you get stuck.
