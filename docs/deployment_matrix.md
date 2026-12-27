# FunASR Deployment Matrix

Use this page to choose the shortest deployment path for a product, demo, benchmark, or internal workflow. Start with the smallest surface that satisfies the job, then move to heavier runtimes only when throughput, latency, or integration requirements demand it.

## Quick decision table

| Path | Best for | Start here | Operational notes |
|---|---|---|---|
| Windows 10/11 x64 | Turn a WAV, MP3 or FLAC into SRT offline without Python | [Download ZIP, 246 MiB](https://github.com/modelscope/FunASR/releases/download/windows-subtitles-v1.0.0/FunASR-windows-x64.zip) · [SHA-256](https://github.com/modelscope/FunASR/releases/download/windows-subtitles-v1.0.0/SHA256SUMS) · [Setup](../runtime/llama.cpp/windows/README.md) | Check the ZIP, extract it in full and open `FunASR.exe`. Includes SenseVoiceSmall Q8 and FSMN-VAD. Requires .NET Framework 4.8. |
| Native Transformers | First Nano transcript, notebooks and Hugging Face Python applications | [Native Fun-ASR-Nano guide](./transformers_native.md) | Transformers **5.17.0 or later**, official `-hf` checkpoint, CPU examples and batching. Python inference, not an HTTP or realtime server. |
| Colab notebook | Browser smoke tests, first evaluation, shareable demos | [Colab quickstart](../examples/colab/) | No local setup; first run downloads model files, GPU runtime is faster. |
| Python API | Notebooks, offline jobs, first model evaluation | [README quick start](../README.md#quick-start) | Lowest ceremony; caller owns batching, retries, and files. |
| OpenAI-compatible API | Private speech API, agents, Dify/LangChain/AutoGen-style clients | [OpenAI API example](../examples/openai_api/) | Easiest integration for apps that already support OpenAI audio APIs. |
| LocalAI | Existing LocalAI servers using SenseVoice | [LocalAI transcription](localai.md) | Prepare SenseVoice and FSMN-VAD together and test both English and Chinese over HTTP. |
| Xinference | Teams that already operate Xinference model serving | [Xinference repository](https://github.com/xorbitsai/inference) | Use a Xinference version containing [xorbitsai/inference#5140](https://github.com/xorbitsai/inference/pull/5140) so Fun-ASR-Nano uses packaged `funasr~=1.3.0` instead of the old pinned git commit. |
| Docker Compose API | Local smoke test or small internal service | [OpenAI API Docker docs](../examples/openai_api/#docker-deployment) | CPU by default; adapt the image before using CUDA in containers. |
| Kubernetes API | Internal speech API for cluster services | [Kubernetes template](../examples/openai_api/kubernetes/) | Starts as private `ClusterIP`; add auth, TLS, network policy, and GPU scheduling before broader exposure. |
| Runtime WebSocket service | Live captions, meetings, call-center streams | [Runtime service docs](../runtime/readme.md) | Use when partial results, endpointing, or long-lived audio streams matter. |
| Python with a local ONNX export | Transcribe a WAV with an already exported offline Paraformer model on CPU | [Local Python example](../runtime/python/onnxruntime/README.md#paraformer) | Install `funasr-onnx` separately. Supply the graph and its matching config, CMVN and tokens; the package is not a model download or a server. |
| ONNX/C++ runtime | High-concurrency CPU services or embedded realtime ASR | [ONNX runtime docs](../runtime/onnxruntime/readme.md) | Keep this path when latency/concurrency is already proven; add text post-processing for fixed business terms before moving to GPU LLMs. |
| vLLM acceleration | Native file transcription or split-engine LLM decoding with Fun-ASR-Nano | [Official native validation](./vllm_official_native_validation.md); [split-engine guide](./vllm_guide.md) | Native: official a4362c94 local snapshot, vLLM 0.27.1, existing-environment functional smoke only, not clean-install or capacity validation. Does not apply to non-autoregressive Paraformer. |
| Local Jev-Tiny decisions | Check a four-second classification example before integrating it into Python | [Deploy Jev-Tiny on CPU](https://www.funasr.com/en/deploy/qwen-audio-jev.html) · [FunASR example](../examples/qwen_audio_jev/README.md) | CPU supports Tiny only. Read answers by question ID. Transcription endpoints do not accept decision requests. |
| Jev audio decisions | Reuse `AutoModelVLLM` across batches of local Choice, Noul or Score requests | [Jev vLLM setup and batch example](../examples/qwen_audio_jev/README.md#jev-vllm) | One BF16-capable NVIDIA GPU and a local Jev or Jev-Tiny checkpoint. Tiny also supports 160 ms decisions from an audio file. |
| MOSS-Transcribe-Diarize | Long-form multi-speaker transcription with timestamps and speaker labels | [Third-party MOSS deployment guide](./moss_transcribe_diarize.md) | OpenMOSS Apache-2.0 model integrated with FunASR `AutoModel`; choose local HF (`backend="hf"`), vLLM (`backend="vllm"`), or SGLang Omni (`backend="sglang"`). The model remains published and maintained by OpenMOSS. |
| MCP server | Claude/Cursor/desktop agent speech tools | [MCP example](../examples/mcp_server/) | Good when the ASR result should be exposed as a local tool. |
| Subtitle generator | SRT/VTT from long audio or video | [Subtitle example](../examples/subtitle/) | Use verbose segments and speaker labels when readability matters. |
| Batch ASR script | Archives, meetings, datasets, repeated offline runs | [Batch example](../examples/batch_asr_improved.py) | Add queueing, manifests, and retry logs for production use. |
| Triton runtime | Specialized high-performance serving | [Triton runtime docs](../runtime/triton_gpu/README.md) | Heavier setup; choose when your team already operates Triton/GPU serving. |

## Common choices

### I want to try FunASR in five minutes

Use the [Colab quickstart](../examples/colab/) when you want a browser-only smoke test, or use the Python API from the README for local work. It is the shortest route for validating installation, model download, device selection, and basic output shape. If you are unsure which model to start with, use the [model selection guide](./model_selection.md).

### I want a local replacement for cloud transcription

Use the OpenAI-compatible API. It exposes `/v1/audio/transcriptions`, `/v1/models`, `/health`, and Swagger docs. Start with `sensevoice`, run `examples/openai_api/smoke_test.sh` or `examples/openai_api/smoke_test.py`, then connect existing SDK or HTTP clients using [client recipes](../examples/openai_api/CLIENTS.md) and [JavaScript/TypeScript recipes](../examples/openai_api/JAVASCRIPT.md). For browser upload or microphone demos, use the [Gradio browser demo](../examples/openai_api/GRADIO.md). For Dify, n8n, HTTP nodes, or webhook workers, follow the [workflow recipes](../examples/openai_api/WORKFLOWS.md). For API gateways, developer portals, and schema-driven imports, use the [OpenAPI spec](../examples/openai_api/OPENAPI.md). Before sharing the service, review the [security and gateway guide](../examples/openai_api/SECURITY.md).

To transcribe a recording on a Linux CPU, follow the [Fun-ASR-Nano example for BentoML and OpenLLM](https://github.com/QwenAudio/Fun-ASR/tree/main/examples/bentoml). Start the local service, upload the sample with `curl` and check the English transcript.

### I already run Xinference

Use Xinference when your stack already standardizes on its model registry,
virtualenv isolation, and serving lifecycle. Make sure your Xinference build
includes [xorbitsai/inference#5140](https://github.com/xorbitsai/inference/pull/5140);
that update moved the Fun-ASR-Nano model specs from an old FunASR git SHA to the
packaged `funasr~=1.3.0` dependency line. For first-time FunASR evaluation or
agent-oriented OpenAI-compatible transcription, start with the native FunASR
OpenAI API example above instead.

### I want a repeatable container demo

From the **FunASR repository root**, with Docker Engine and the Docker Compose plugin available, start a local SenseVoice CPU service. This command does not overwrite an existing `.env`; its explicit settings override inherited port, device and model values for this launch. The host listener is loopback only, not an authentication gateway. Review the [security and gateway guide](../examples/openai_api/SECURITY.md) before sharing it.

```bash
FUNASR_HOST_PORT=127.0.0.1:8000 FUNASR_DEVICE=cpu FUNASR_MODEL=sensevoice \
  docker compose -f examples/openai_api/docker-compose.yml up --build
```

Keep Compose running in that terminal. Open a **second terminal at the same repository root** and use Python 3.10 or newer; this smoke client only needs the standard library, not a host FunASR installation:

```bash
python3 examples/openai_api/smoke_test.py --base-url http://127.0.0.1:8000 --model sensevoice --response-format verbose_json
```

The client downloads a public Chinese sample only if `sample.wav` is missing in the current directory; an existing file is reused. It prints health, model metadata and transcription JSON. Inspect the text yourself: a successful exit does not certify recognition quality or concurrency. The client sends no Authorization, and the security guide's transcription-only gateway denies the metadata routes used by this smoke test. Keep the request on the local endpoint and avoid retaining sensitive audio or unredacted output.

This CPU image copies the example server but installs FunASR from PyPI. It is not a locked dependency environment; record the resolved package versions and image digest before making reproducibility claims. Changing `FUNASR_DEVICE` alone does not add CUDA dependencies or container GPU access. Prepare and validate a GPU image and scheduling separately; use the [complete HTTP deployment guide](../examples/openai_api/README.md#docker-deployment) and the selected model's serving requirements.

### I want an internal Kubernetes service

Use the [Kubernetes template](../examples/openai_api/kubernetes/) for a private `ClusterIP` OpenAI-compatible API with persistent model cache, `/health` probes, and a port-forward smoke-test path. Keep the CPU default until you have a CUDA-capable image and cluster GPU scheduling in place.

### I need streaming or live captioning

Use the runtime WebSocket service. Validate chunk size, VAD, endpointing, punctuation, speaker diarization, reconnect behavior, and client backpressure with real audio before production rollout.

### I already have high-concurrency ONNX and need hotwords

Do not move an entire working CPU ONNX/C++ realtime stack to a GPU LLM only
because the current path lacks hotwords. First decide what "hotword" means in
your product:

- For fixed company names, product names, or common misrecognitions, keep the
  ONNX path and add deterministic text post-processing on final results. This
  preserves proven CPU concurrency and is easier to audit.
- For true decoder-time biasing, pronunciation ambiguity, or multilingual
  accuracy gaps, test a GPU path such as Fun-ASR-Nano or Qwen3-ASR, but size it
  against your target first-token latency, final latency, audio chunk length,
  VAD policy, and simultaneous speaking sessions.
- If both are needed, use the GPU model only where it wins on quality or
  language coverage, and keep ONNX for the high-volume traffic that already
  meets latency and accuracy requirements.

When opening a deployment issue, include your current ONNX concurrency, CPU
cores, target terms, acceptable end-to-end latency, GPU model, model command,
and whether hotwords are post-recognition corrections or decoder-time biasing.

### I need more LLM-based ASR throughput

Use the vLLM path for Fun-ASR-Nano. Benchmark with your own audio distribution and watch GPU memory, tensor parallel size, first-token latency, and warmup time.

### I want to run Fun-ASR-Nano on Ascend NPU

Fun-ASR-Nano's LLM-based path is documented and validated for CUDA/vLLM, standard PyTorch CPU/GPU runs, and CPU/edge GGUF runtimes. Ascend NPU (`torch_npu`) is still not an official production runtime for this model. Do not assume that a SenseVoice or Paraformer NPU deployment means Fun-ASR-Nano will also work, because Nano also exercises the Qwen decoder, `inputs_embeds`, and backend-specific autocast/operator paths.

A community smoke test in [#3034](https://github.com/modelscope/FunASR/issues/3034) confirmed that the PyTorch `AutoModel(..., device="npu:*")` path can now enter the NPU backend after the autocast device fix, and produced the expected transcript on a 310P3 with `torch_npu 2.5.1` / CANN 8.5.1. That run was much slower than CPU (`rtf_avg` about 124 on NPU vs about 1.9 on CPU), so treat it as compatibility evidence, not a performance recommendation. The same report showed `AutoModelVLLM` on `vllm_ascend 0.9.2rc1` failing inside Qwen3 rotary embedding / `TransData` operator support; debug that path as a vLLM-Ascend runtime/operator issue and capture logs with `ASCEND_LAUNCH_BLOCKING=1`.

On newer hardware/software (Ascend `910B4-1`, Driver `26.2.rc1`, CANN `9.3.0-beta.1`, `torch 2.10.0+cpu`, `torch_npu 2.10.0.post7`, `vllm 0.34.1.dev22+gd8d21c553` with `VLLM_VERSION=0.34.0`, `vllm_ascend 0.19.1rc2.dev4286+ga0b3985b4`, `FunASR 1.4.30`), both PyTorch `AutoModel` (`fp32`/`bf16`) and `AutoModelVLLM` (`bf16`/`fp16`, with `ACL graph replay` and timestamps) matched CPU output on the bundled 5.6 s Chinese sample; `AutoModelVLLM(..., dtype="fp32")` still failed in `vllm-ascend`'s `aclnnScatterPaKvCache` (`EZ0020`, supports `fp16`/`bf16`/`int8` only). FunASR defaults `VLLM_WORKER_MULTIPROC_METHOD=spawn` when `device` is `npu*` to avoid the forked-subprocess NPU re-initialization error; wrap Python script entrypoints in `if __name__ == "__main__":`. See [docs/ascend_npu.md](./ascend_npu.md) for the exact scope and timings.

If you are adapting this backend, keep the first PR narrow: start with `torch.bfloat16`, capture `torch` / `torch_npu` / CANN / driver / NPU model, separate PyTorch `AutoModel` from `AutoModelVLLM`, and attach the minimal command plus full stack trace.

## Readiness checklist

- Pick a model alias and pin it in deployment notes.
- Record FunASR version, model version, device, CUDA/PyTorch version, Docker image tag, and command line.
- Run a short public smoke sample and at least one realistic private sample.
- Log audio duration, model, device, latency, response format, and error type for every request.
- Add upload-size limits, authentication, TLS, and rate limits before exposing an API outside a trusted network; use the [security and gateway guide](../examples/openai_api/SECURITY.md) to plan the boundary.
- For hotword or correction requirements, record whether the change is
  deterministic post-processing or decoder-time biasing, then benchmark quality
  and latency before replacing an existing runtime.
- For streaming, test silence, noise, overlapping speakers, long sessions, reconnects, and slow clients.
- For benchmark claims, include input duration, hardware, batch size, model, runtime path, and whether model download/warmup time is excluded.

## When to open an issue

Use [Deployment Help](https://github.com/modelscope/FunASR/issues/new?template=deployment_help.md) for runtime, Docker, vLLM, Triton, Android, browser, or agent integration problems. Include your deployment path, exact command/config, logs, model, device, and audio characteristics.
