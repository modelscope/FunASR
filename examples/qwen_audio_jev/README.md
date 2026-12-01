# Identify an instrument with FunASR and Qwen-Audio-Jev

[简体中文](README_zh.md)

Suppose you are tagging a four-second music clip. A transcript answers "what was said?" Here the question is "which of these ten instruments do I hear?" Use the FunASR Python SDK to ask Jev-Tiny the latter question and write one machine-readable `decision.json`.

FunASR is the toolkit, not the checkpoint. Use an ASR model such as Fun-ASR for words, [SenseVoice](https://github.com/QwenAudio/SenseVoice) for transcription and its supported speech/event labels, or [FunClip](https://github.com/modelscope/FunClip) for transcript-based editing. Choose Jev when you can specify the question and the allowed answers. A decision is not free-form chat, a transcript, diarization or an event timestamp.

## Prepare the environment and checkpoint

Use Bash on Linux with Git, Python 3.12, FFmpeg and one allocated BF16-capable NVIDIA GPU. Start from a Python with a working CUDA build of PyTorch and matching TorchAudio ([PyTorch installation](https://pytorch.org/get-started/locally/)). Do not upgrade a shared environment. From a new directory, with permission to fetch source and dependencies:

```bash
set -eu
git clone https://github.com/modelscope/FunASR.git
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git
export FUNASR_SOURCE="$PWD/FunASR" JEV_SOURCE="$PWD/Qwen-Audio-Jev"
git -C "$JEV_SOURCE" switch --detach d8b50fd5b5f68356b8e96b9e5b4386071ae21f39
export CUDA_VISIBLE_DEVICES=0  # replace with the one physical GPU allocated to you
python3.12 -c 'import torch, torchaudio; assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()'
python3.12 "$JEV_SOURCE/scripts/setup_hf.py" --venv "$PWD/.venv"
source "$PWD/.venv/bin/activate"
python -m pip install -e "$FUNASR_SOURCE" -r "$JEV_SOURCE/requirements/hf.txt"
python -m pip check
ffmpeg -version
```

Use a FunASR checkout containing this example. An unpinned PyPI install is not a substitute for that checkout. The Jev checkout supplies the runner and the public clip, not the weights. If a complete Tiny export is already available, set `export JEV_CHECKPOINT=/absolute/path/to/snapshot`. Otherwise, only with permission for a first-time weight download, run:

```bash
export JEV_CHECKPOINT="$PWD/weights/jev-tiny"
python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny", revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d", local_dir=os.environ["JEV_CHECKPOINT"])'
```

## Make and read the decision

In the same shell, run the [official instrument question](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/d8b50fd5b5f68356b8e96b9e5b4386071ae21f39/examples/choice.json) on the bundled `examples/audios/choice.wav`. Inference can run offline once the code, dependencies and complete checkpoint are present. No microphone, upload or hosted service is needed.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python "$FUNASR_SOURCE/examples/qwen_audio_jev/classify_instrument.py" \
  --jev-source "$JEV_SOURCE" --checkpoint "$JEV_CHECKPOINT" --output decision.json
python -c 'import json; r=json.load(open("decision.json")); print(r["decision"]["answers"]["instrument_family"]["choice"])'
```

Success is exit 0 and a new JSON file. The outer `key` identifies the request (`instrument-demo`); the inner `instrument_family` identifies the question. Its `choice` is a string from the supplied options. Tiny returned `bass` on this example. This single result is not an accuracy estimate; a forced choice can be wrong even if every candidate is unsuitable.

The demo was exercised with the public Tiny revision above on one NVIDIA L20Z, Python 3.12.3, an existing environment and a verified local snapshot, with networking disabled. This was not a clean-install test or a benchmark.

## Application contract

- Construct `AutoModel(model="Qwen-Audio-Jev", jev_checkpoint=local_path, device="cuda:0", disable_update=True)`. Both variants use the same registry name. To use full Jev, point to its own [complete checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev/tree/b75807fcec42050ab711902df7d75e9ecf4c0f95). This path uses the official runner with Transformers 5.3.0, not a separate native Transformers PR.
- Call `generate(input=request, key="instrument-demo", jev_base_dir=...)` with a decision dictionary, not an audio URL. Resolve the example's relative audio paths against the official checkout's `examples/` directory. Accept only local audio the user authorized. Read `rows[0]["decision"]["answers"][question_id]`, not the ASR field `text`. A model answer is not authorization to act.
- Use `choice` for named alternatives, `noul` for a binary judgment and `score` for an ordered rubric. See the [task-specific fixtures](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/d8b50fd5b5f68356b8e96b9e5b4386071ae21f39/examples); the outputs are not interchangeable confidence scores. Tiny alone supports step-by-step decisions on one file, every 160 ms. Set `pad_final_chunk=True` to accept an incomplete last step. This is not a microphone session.
- A list is processed in order with a fresh local worker per request. It is not a warm batched server; if a request raises, the list is not partially returned. Bound concurrency and track each request separately in an application. The ASR WebSocket and transcription endpoint do not serve this contract.
- All script arguments are filesystem paths. The output must be new and its parent writable. Preflight rejects a missing example/checkpoint path or an existing output with exit 2. A runner failure exits nonzero: do not consume the output. Set GPU visibility **before** starting Python; check snapshot completeness or address memory pressure before retrying. Do not automatically fetch weights or resubmit unchanged invalid inputs. Set a private `jev_work_dir` only for diagnosis; it may retain audio and worker logs.
