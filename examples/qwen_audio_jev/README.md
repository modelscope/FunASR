# Audio decisions with FunASR and Qwen-Audio-Jev

[简体中文](README_zh.md)

[Which instrument is playing?](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-instrument) · [Rate your own speech recording](https://funaudiollm-qwen-audio-jev.hf.space/?demo=rate-my-speech)

In the browser, choose **Decide with Tiny**. Selecting or recording audio sends it to the public demo. For private clips, [run Tiny locally](#jev-cpu). You can classify music or score recording quality without a GPU or a source checkout.

[Command-line setup](https://www.funasr.com/en/deploy/qwen-audio-jev.html) · [Source examples and JSON export](#jev-source) · [GPU batching](#jev-vllm) · [Fine-tuning](finetune/README.md) · [Choose a model](../../docs/model_selection.md)

<a id="prepare-the-environment-and-checkpoint"></a>
<a id="jev-cpu"></a>

## Run Jev-Tiny on CPU

Start in an empty directory on Linux with Bash, Python 3.12 and FFmpeg. Skip this block if your virtual environment already has compatible PyTorch and torchaudio builds.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
```

Save the `qwen_audio_jev-*.whl` file from the [latest SDK release](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/latest) in this directory. Keep the original filename. If your FunASR installation predates Jev support, update it with `python -m pip install -U funasr`. The `[hf]` extra installs the SDK’s inference dependencies.

```bash
(
  wheel=(./qwen_audio_jev-*.whl)
  [[ ${#wheel[@]} == 1 && -f ${wheel[0]} ]] || { echo "Keep exactly one Jev wheel here" >&2; exit 1; }
  python -m pip install funasr huggingface_hub "${wheel[0]}[hf]"
)
```

Set `export JEV_CHECKPOINT=/absolute/path/to/jev-tiny` if you have a complete local Tiny snapshot. Otherwise download the weights once.

```bash
export JEV_CHECKPOINT="$PWD/weights/jev-tiny"
python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny", revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d", local_dir=os.environ["JEV_CHECKPOINT"])'
```

### Identify an instrument

Save the [four-second sample](https://raw.githubusercontent.com/QwenAudio/Qwen-Audio-Jev/main/examples/audios/choice.wav) as `choice.wav` in the same directory. Run this block there. The model chooses from the ten supplied labels. On the sample, Tiny returned `bass`.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python - <<'PY'
import os
from funasr import AutoModel

model = AutoModel(model="Qwen-Audio-Jev", device="cpu",
                  jev_checkpoint=os.environ["JEV_CHECKPOINT"], disable_update=True, disable_pbar=True)
request = {
    "task": "choice",
    "question_id": "instrument_family",
    "audio": ["choice.wav"],
    "question": "Listen to audio_0 and identify the instrument family.",
    "criteria": dict.fromkeys("bass brass flute guitar keyboard mallet organ reed string vocal".split()),
}
answer = model.generate(input=request)[0]["decision"]["answers"]["instrument_family"]
print(answer["choice"])
PY
```

### Rate your own speech recording

After setup, you can run this block on its own. Save a speech clip of up to 30 seconds as `speech.wav`. The question and scale match the [online demo](https://funaudiollm-qwen-audio-jev.hf.space/?demo=rate-my-speech). Read `mapped_score` for the model’s estimate of recording quality from 1 to 5. The raw `score` uses indices 0 to 4.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python - <<'PY'
import os
from funasr import AutoModel

model = AutoModel(model="Qwen-Audio-Jev", device="cpu",
                  jev_checkpoint=os.environ["JEV_CHECKPOINT"], disable_update=True, disable_pbar=True)
request = {
    "task": "score",
    "audio": ["speech.wav"],
    "question": "Rate the overall perceived speech quality of audio_0 from very poor to excellent.",
    "criteria": ["Very poor (1)", "Poor (2)", "Fair (3)", "Good (4)", "Excellent (5)"],
    "score_values": [1, 2, 3, 4, 5],
}
answer = model.generate(input=request)[0]["decision"]["answers"]["q1"]
print(round(answer["mapped_score"], 2))
PY
```

To repeat a custom browser decision, expand **Run this Tiny decision locally** under the result. Follow the [CPU CLI guide](https://github.com/QwenAudio/Qwen-Audio-Jev#try-tiny-on-cpu) to set up the Jev checkout and weights. Save the copied JSON as `request.json` in the repository root. For your own recordings, replace the audio paths with local WAV files. Keep the option order and `question_id`, then run the command shown in the demo. The demo uses `q1` and the instrument example above uses `instrument_family`. Changing the ID can change [which instrument wins](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/choice_candidates.jsonl).

<a id="jev-source"></a>

## Optional source examples and JSON export

Use a separate checkout if you want to edit the adapter, write `decision.json` with the example script or run all three bundled tasks together. The original CPU and GPU checks used [Jev revision 951c24d](https://github.com/QwenAudio/Qwen-Audio-Jev/commit/951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8).

Start in a new directory on x86-64 Linux with Bash, Git, Python 3.12 and FFmpeg. Tiny can run locally on CPU in float32. For full Jev, or to use BF16 with Tiny, select one allocated NVIDIA GPU. CPU support here is for the native Python runner, not vLLM.

Use **one dedicated environment** throughout. Set `JEV_DEVICE` below to `cpu` for Tiny or `cuda:0` for the single-GPU path. The example installations fetch software, not weights. The CUDA wheels require glibc 2.28+ and a CUDA 12.8-compatible driver; for another driver use the [PyTorch instructions](https://pytorch.org/get-started/locally/).

If your Python 3.12 virtual environment already has matching PyTorch and torchaudio builds, set `export JEV_DEVICE=cpu` or `export JEV_DEVICE=cuda:0` and skip the first block.

```bash
set -eu
export JEV_DEVICE=cpu  # or cuda:0
python3.12 -m venv .venv
source .venv/bin/activate
case "$JEV_DEVICE" in
  cpu)    wheel_index=cpu ;;
  cuda:0) wheel_index=cu128 ;;
  *) echo "Choose cpu or cuda:0" >&2; exit 2 ;;
esac
python -m pip install --index-url "https://download.pytorch.org/whl/$wheel_index" torch torchaudio
```

For GPU inference, keep the `CUDA_VISIBLE_DEVICES` value set by your scheduler or container.
Within a process that sees one allocated GPU, `cuda:0` means that GPU, even
when its host index is 3. On a machine you manage yourself, select the GPU
you are authorized to use before starting Python. CPU users can skip this.

In that same shell, with permission to fetch source and dependencies:

```bash
set -eu
python -c 'import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 12), "Activate a dedicated Python 3.12 venv"'
python -c 'import torch, torchaudio'
if [ "$JEV_DEVICE" = cuda:0 ]; then
  python -c 'import torch; assert torch.version.cuda and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Check the CUDA pair and allocated GPU"'
fi
ffmpeg -version
git clone https://github.com/modelscope/FunASR.git
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git
export FUNASR_SOURCE="$PWD/FunASR" JEV_SOURCE="$PWD/Qwen-Audio-Jev"
torch_pin=$(python -c 'from importlib.metadata import version; print(version("torch"))')
audio_pin=$(python -c 'from importlib.metadata import version; print(version("torchaudio"))')
python -m pip install "torch==$torch_pin" "torchaudio==$audio_pin" \
  -r "$JEV_SOURCE/requirements/hf.txt" -e "$JEV_SOURCE" -e "$FUNASR_SOURCE"
python -m pip check
```

Set `JEV_CHECKPOINT` to the complete Tiny snapshot. If needed, run the [weight download command above](#jev-cpu) in this shell.

## Make and read the decision

In the same shell, run the [official instrument question](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/choice.json) on the bundled `examples/audios/choice.wav`. Inference can run offline once the code, dependencies and complete checkpoint are present. No microphone, upload or hosted service is needed.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python "$FUNASR_SOURCE/examples/qwen_audio_jev/classify_instrument.py" \
  --device "$JEV_DEVICE" --jev-source "$JEV_SOURCE" --checkpoint "$JEV_CHECKPOINT" --output decision.json
python -c 'import json; r=json.load(open("decision.json")); print(r["decision"]["answers"]["instrument_family"]["choice"])'
```

Success is exit 0 and a new JSON file. The outer `key` identifies the request (`instrument-demo`); the inner `instrument_family` identifies the question. Its `choice` is a string from the supplied options. Tiny returned `bass` on this example. This single result is not an accuracy estimate; a forced choice can be wrong even if every candidate is unsuitable.

The same Tiny snapshot returned `bass` on CPU with no visible GPU and on one NVIDIA L20Z. Both runs were offline on x86-64 Linux with Python 3.12.3, CUDA builds of PyTorch/TorchAudio 2.10.0 and Transformers 5.3.0. This checks one clip, not accuracy, speed or a fresh CPU-wheel installation.

## Run Choice, Noul and Score with one model load

Try [speaker comparison](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-speakers) or [speech quality scoring](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-score) in your browser. To run both locally alongside the instrument question, use the Tiny CPU environment above. The [three requests](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/batch.jsonl) use four bundled WAV files.

```bash
python - <<'PY'
import json
import os
from pathlib import Path
from funasr import AutoModel

examples = Path(os.environ["JEV_SOURCE"]) / "examples"
requests = [json.loads(line) for line in
            (examples / "batch.jsonl").read_text(encoding="utf-8").splitlines()]
model = AutoModel(model="Qwen-Audio-Jev", device="cpu",
                  jev_checkpoint=os.environ["JEV_CHECKPOINT"],
                  disable_update=True, disable_pbar=True)
rows = model.generate(input=requests, key=["music", "pair", "quality"],
                      batch_size=3, jev_base_dir=str(examples))
answers = {row["key"]: row["decision"]["answers"] for row in rows}
print(answers["music"]["instrument_family"]["choice"])
print(answers["pair"]["same_speaker"]["noul"])
print(answers["quality"]["speech_quality"]["mapped_score"])
PY
```

On one CPU run, Tiny chose `bass`, estimated a same-speaker probability of 0.997 and rated speech quality 4.13 on the supplied 1–5 scale. Use `mapped_score` for that scale. The raw `score` uses indices 0–4. A speaker match probability alone cannot establish identity.

With an SDK that supports batching, `batch_size=3` lets `infer_batch` process three requests in order in one worker. It loads the weights once and exits after the batch. A fourth request starts a new worker. The default batch size of one and older SDKs without `infer_batch` launch a worker per request. A failure raises an exception without returning partial results or retrying the batch.

## Application contract

For a Choice request with descriptions, the SDK used here accepts a named object, for example `"criteria": {"zither": "plucked", "bass": null}`. Keep that order when serializing; a JSON encoder that sorts keys changes which candidate comes first. A list of names is not equivalent: the parser uses each name as its own description. The [newer Jev record-array format](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/docs/input-output.md) preserves order and descriptions across sorting encoders, and works with the native SDK above.

For native CPU inference, pass `device="cpu"` to `AutoModel` and use the Tiny checkpoint. Update the SDK if your older runner only accepts one GPU. Requesting an unavailable CUDA device does not opt into CPU inference. The output keys are the same on both devices; probability values need not be identical.

- Construct `AutoModel(model="Qwen-Audio-Jev", jev_checkpoint=local_path, device="cuda:0", disable_update=True)`. Both variants use the same registry name. To use full Jev, point to its own [complete checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev/tree/b75807fcec42050ab711902df7d75e9ecf4c0f95). This path uses the official runner with the Transformers range declared in the Jev requirements.
- Call `generate(input=request, key="instrument-demo", jev_base_dir=...)` with a decision dictionary, not an audio URL. Resolve the example's relative audio paths against the official checkout's `examples/` directory. Accept only local audio the user authorized. Read `rows[0]["decision"]["answers"][question_id]`, not the ASR field `text`. A model answer is not authorization to act.
- Use `choice` for named alternatives, `noul` for a binary judgment and `score` for an ordered rubric. See the [task-specific fixtures](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/main/examples); the outputs are not interchangeable confidence scores. Tiny alone supports step-by-step decisions on one file, every 160 ms. Set `pad_final_chunk=True` to accept an incomplete last step. This is not a microphone session.
- Bound concurrency and track each request separately in an application. The ASR WebSocket and transcription endpoint do not serve this contract.
- To match decisions to jobs, call `generate(input=[request_a, request_b], key=["job-a", "job-b"], jev_base_dir=...)`. Each result carries the corresponding string in `row["key"]`, independently of its inner `question_id`. Supply one nonempty string per request; a length mismatch fails before the first worker runs. Omitting `key` generates identifiers; a single string labels every row alike, so don't use it to distinguish jobs.
- Write `decision.json` to a new path **outside the checkpoint**. Its directory must already exist, be writable, and support hard links (a local Linux filesystem works). An existing output, including a dangling symlink, or a path inside the checkpoint is rejected before inference with exit 2. A write failure such as a full disk does not publish a partial decision; another process's output is never replaced.
- A runner failure exits nonzero: do not consume the output. Set GPU visibility **before** starting Python; check snapshot completeness or address memory pressure before retrying. Do not automatically fetch weights or resubmit unchanged invalid inputs. Set a private `jev_work_dir` only for diagnosis; it may retain audio and worker logs.

<a id="jev-vllm"></a>

## Use the FunASR vLLM split engine

`AutoModelVLLM` recognizes a local Jev or Jev-Tiny export from its
`config.json`. FunASR runs the official audio encoder and adaptor, then passes
the assembled prompt embeddings to vLLM’s Qwen3.5 text decoder. FunASR selects
the decision positions from the returned token hidden states and runs Jev’s
Choice, Noul and Score heads.

Start in a new directory on Linux with Git, Python 3.12, FFmpeg and one
BF16-capable NVIDIA GPU. Use a FunASR release with the split engine and its CLI. Keep the single-GPU allocation from
your scheduler; do not replace its device index or UUID with host GPU 0.
The default reference mode uses IEEE FP32 matmuls.

```bash
set -e
python3.12 -m venv .venv-jev-vllm
. .venv-jev-vllm/bin/activate
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git Jev-vllm
export JEV_SOURCE="$PWD/Jev-vllm"
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
python -m pip install vllm torch torchaudio transformers openai-whisper funasr -e "$JEV_SOURCE"
python -m pip check
python -c 'import torch; assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Expected one allocated BF16-capable GPU"'
```

Only to reproduce the reference GPU stack in a separate environment, add `-c "$JEV_SOURCE/requirements/vllm-reference.txt"` to the install command above.

Set `export JEV_CHECKPOINT=/absolute/path/to/jev-tiny` to the complete local
Tiny snapshot described above. The first load copies the text-backbone weights
shard by shard into a reusable cache. Allow about 1.4 GiB for Tiny or 63.6 GiB for the full model,
plus the tokenizer and configuration files. The default cache
is `$XDG_CACHE_HOME/funasr/jev-backbone`, or `~/.cache/funasr/jev-backbone`
when `XDG_CACHE_HOME` is unset. Set `backbone_cache_dir` on the constructor to
choose another directory outside the original checkpoint.

```python
import json
import os
from pathlib import Path

from funasr.auto.auto_model_vllm import AutoModelVLLM


def main():
    examples = Path(os.environ["JEV_SOURCE"]) / "examples"
    names = ["choice", "noul"]
    requests = [json.loads((examples / f"{name}.json").read_text()) for name in names]
    engine = AutoModelVLLM(model=os.environ["JEV_CHECKPOINT"], max_model_len=2048,
                           max_num_seqs=2, gpu_memory_utilization=0.30)
    rows = engine.generate(requests, key=names, batch_size=2, jev_base_dir=examples)
    print(rows[0]["decision"]["answers"]["instrument_family"]["choice"])


if __name__ == "__main__":
    main()
```

FunASR prepares at most the worker’s `max_num_seqs` requests per pooling call.
Pass `batch_size` for smaller batches. Keep the model instance for
subsequent calls. Tiny also accepts the file-based streaming request described
above. To run the Choice example with the same engine from the official CLI, use

```bash
qwen-audio-jev --backend vllm --gpu-memory-utilization 0.30 --input "$JEV_SOURCE/examples/choice.json"
```

<a id="jev-live"></a>

### Receive live Jev-Tiny waveform packets

**When should a voice assistant reply?** The example below checks for speech every 160 ms.
A speaker can pause mid-sentence. [Listen to two clips with 512 ms of silence added to each](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=en)
and decide who has finished speaking.
[Download the clips and reproduce turn detection on CPU](../../docs/turn_detection.md).
[Use Jev-Tiny to time replies in LiveKit Agents](../../docs/agent_integration.md#livekit-agents).

In the [Jev-Tiny demo on Hugging Face](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion), choosing a file or recording uploads
your audio (0.1–30 seconds). Select **Check turn** to see the probability that the speaker
has finished by the end of the clip. For private audio, [run the check locally on CPU](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/tasks/turn_completion/README.md#try-your-own-wav-on-cpu).

Use the default vLLM installation above. For a source checkout with live audio support, run `python -m pip install -e /path/to/FunASR` and `python -m pip check`.
Pass an iterable that supplies mono float waveforms at 16 kHz as audio arrives.

```python
import os
from funasr.auto.auto_model_vllm import AutoModelVLLM


def detect_speech(packets):
    engine = AutoModelVLLM(model=os.environ["JEV_CHECKPOINT"], jev_precision="native",
                           max_model_len=2048, gpu_memory_utilization=0.30)
    session = engine.streaming_session(task="noul", question="Is human speech active now?",
                                       question_id="vad")
    for packet in packets:
        yield from session.push(packet)
    yield from session.finish(pad_final_chunk=True)
```

One complete 2,560-sample window produces one decision. The session holds smaller packets
until a window is complete. A partial final window requires explicit padding and reports the
actual audio end. Each recording has its own session. The engine serializes its GPU calls.

The native engine encodes each acoustic window once and submits its growing causal text prefix
to vLLM for pooling. The context limit includes the question and two positions per window.
Check VAD thresholds and score calibration on this path. BF16 probabilities and labels can
differ from reference inference and from complete-file batches.

### Reproduce the two-request validation

On one NVIDIA L20Z with 81,559 MiB of memory, the following settings ran the
public Jev examples with two requests per batch. Use the same `generate` call
as above and set `JEV_CHECKPOINT` to the matching local export.

```python
# For Jev-Tiny use gpu_memory_utilization=0.30. This configuration is for the full model.
model = AutoModelVLLM(
    model=os.environ["JEV_CHECKPOINT"],
    max_model_len=2048,
    max_num_seqs=2,
    gpu_memory_utilization=0.88,
)
```

Both Jev modes use eager execution. The default `jev_precision="reference"` evaluates each complete text prefix in
its original accumulation order inside the vLLM pooling worker. FunASR groups
requests for scheduling and gathers every decision marker before applying the
three output heads. Use IEEE FP32 matmuls for this mode. If a CUDA environment
sets `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, unset it before launching Python.

For optimized vLLM attention and fused experts, pass `jev_precision="native"`
to `AutoModelVLLM`. Its BF16 probabilities and scores can vary with batch
composition. Both modes use the same checkpoint cache and request format.

On the tested GPU, the default mode matched the release reference for the
complete decoder inputs, decision hidden states, all three raw heads, and
response JSON across Tiny choice, noul, score and the three streaming files
(25, 22 and 73 steps), plus the three offline base examples. Each batch size
(1 and 2) covers 126 decision positions. The full model's score example
returns the reference expected index of 3.61118.

The paired GPU test in
[`tests/test_qwen_audio_jev_vllm_precision.py`](../../tests/test_qwen_audio_jev_vllm_precision.py)
regenerates the reference from the local public checkpoints. Its module
docstring lists the environment variables for the two Python installations.

<a id="jev-http"></a>

## Serve complete clips with upstream vLLM

[vLLM #77316](https://github.com/vllm-project/vllm/pull/77316) added Jev and Jev-Tiny to main. The v0.36.0 release does not include the change. For a standalone HTTP service, check that your isolated `vllm[audio]` environment registers `JevForAudioDecision` before starting the server.

```sh
python -c 'from vllm import ModelRegistry; assert "JevForAudioDecision" in ModelRegistry.get_supported_archs(), "vLLM build lacks Jev"'
vllm serve FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --host 127.0.0.1 --max-model-len 8192
```

Send one or two recordings to `/v1/systemone` using the [upstream request format](https://github.com/vllm-project/vllm/blob/main/docs/models/structured_decisions_models.md#qwen-audio-jev). Include `state` (use `null` for default roles) and put instructions inside each question in `questions`. This route needs no FunASR plugin. For Python batching, the existing `AutoModelVLLM` result format, or live Tiny packets, use the [split engine](#jev-vllm).

Once the server is ready, run `python examples/vllm_systemone.py` in the [Jev checkout](https://github.com/QwenAudio/Qwen-Audio-Jev) to test it with the bundled four-second clip.
