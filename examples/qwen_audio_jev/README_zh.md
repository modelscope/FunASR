# 用 FunASR 和 Qwen-Audio-Jev 识别乐器、评估录音质量

[English](README.md)

[听听这四秒里演奏的是什么乐器](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-instrument) · [给自己的语音录音打分](https://funaudiollm-qwen-audio-jev.hf.space/?demo=rate-my-speech)

网页上点击 **Decide with Tiny** 就能查看结果。选择文件或录音时，音频会上传到公开演示服务。私密录音请[在本机运行 Tiny](#jev-cpu)。两种任务都能用 CPU 完成，无需克隆源码仓库。

[命令行部署](https://www.funasr.com/deploy/qwen-audio-jev.html) · [源码示例和 JSON 导出](#jev-source) · [GPU 批处理](#jev-vllm) · [微调](finetune/README_zh.md) · [使用场景和模型选择](../../docs/model_selection_zh.md)

<a id="准备一次"></a>
<a id="jev-cpu"></a>

## 在 CPU 上运行 Jev-Tiny

在 Linux 上准备 Bash、Python 3.12 和 FFmpeg，从空目录开始。如果虚拟环境里已经装好了匹配的 PyTorch 和 torchaudio，可以跳过这一步。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
```

从 [SDK 最新发行版](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/latest)的附件下载 `qwen_audio_jev-*.whl` 到当前目录，保留原文件名。如果本机的 FunASR 还不支持 Jev，可用 `python -m pip install -U funasr` 更新。`[hf]` 会一并安装 SDK 的推理依赖。

```bash
(
  wheel=(./qwen_audio_jev-*.whl)
  [[ ${#wheel[@]} == 1 && -f ${wheel[0]} ]] || { echo "Keep exactly one Jev wheel here" >&2; exit 1; }
  python -m pip install funasr huggingface_hub "${wheel[0]}[hf]"
)
```

本机已有完整的 Tiny 快照时，用 `export JEV_CHECKPOINT=/绝对路径/jev-tiny` 指向该目录。首次使用时可下载权重。

```bash
export JEV_CHECKPOINT="$PWD/weights/jev-tiny"
python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny", revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d", local_dir=os.environ["JEV_CHECKPOINT"])'
```

### 识别乐器

把[四秒示例](https://raw.githubusercontent.com/QwenAudio/Qwen-Audio-Jev/main/examples/audios/choice.wav)保存到当前目录，命名为 `choice.wav`，然后运行下面的命令。模型从十个候选标签中选一个。我们用 Tiny 测得的结果是 `bass`（贝斯）。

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

### 给自己的语音录音打分

装好环境并设置好 `JEV_CHECKPOINT` 后，可以直接运行这一步。将一段不超过 30 秒的语音保存为 `speech.wav`。问题和量表与[在线演示](https://funaudiollm-qwen-audio-jev.hf.space/?demo=rate-my-speech)一致。读取 `mapped_score` 可得到模型对录音质量的 1 到 5 分估计，原始 `score` 使用 0 到 4 的下标。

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

要复现自己在网页上修改过的问题，展开结果下方的 **Run this Tiny decision locally**。按 [CPU 命令行指南](https://github.com/QwenAudio/Qwen-Audio-Jev#try-tiny-on-cpu) 准备好 Jev 仓库和权重，把复制的 JSON 保存为仓库根目录下的 `request.json`，再运行网页给出的命令。使用自己的录音时，把音频路径换成本地 WAV 文件。保留选项顺序和 `question_id`。网页用 `q1`，上面的乐器示例用 `instrument_family`。[改变问题编号也可能改变首选乐器](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/choice_candidates.jsonl)。

<a id="jev-source"></a>

## 可选的源码示例和 JSON 导出

要修改适配器、用示例脚本写出 `decision.json`，或批量运行三种任务，可在新目录按下面的步骤使用源码。原有的 CPU 和 GPU 验证使用了 [Jev 修订 951c24d](https://github.com/QwenAudio/Qwen-Audio-Jev/commit/951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8)。

在 x86-64 Linux 上准备 Bash、Git、Python 3.12 和 FFmpeg，从新的工作目录开始。没有 GPU 可以用 CPU 以 float32 运行 Tiny。完整版 Jev，或使用 BF16 的 Tiny，需要一张已分配且支持 BF16 的 NVIDIA GPU。这里的 CPU 路径只适用于原生 Python 推理，不适用于 vLLM。

从安装到运行都使用**同一个专用虚拟环境**。下面把 `JEV_DEVICE` 设为 `cpu` 就运行 Tiny；改为 `cuda:0` 就走单卡路径。此处下载的是软件，不是模型权重。CUDA 安装示例需要 glibc 2.28 及以上和支持 CUDA 12.8 的驱动；其他驱动请在专用环境中按 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)选择对应组合。

如果已经在 Python 3.12 虚拟环境中安装了匹配的 PyTorch 和 torchaudio，只需设置 `export JEV_DEVICE=cpu` 或 `export JEV_DEVICE=cuda:0`，直接跳到下一个代码块。

```bash
set -eu
export JEV_DEVICE=cpu  # 用单卡时改为 cuda:0
python3.12 -m venv .venv
source .venv/bin/activate
case "$JEV_DEVICE" in
  cpu)    wheel_index=cpu ;;
  cuda:0) wheel_index=cu128 ;;
  *) echo "Choose cpu or cuda:0" >&2; exit 2 ;;
esac
python -m pip install --index-url "https://download.pytorch.org/whl/$wheel_index" torch torchaudio
```

使用 GPU 时，保留调度器或容器设置的 `CUDA_VISIBLE_DEVICES`。只分到一张卡时，进程内的 `cuda:0` 就是那张卡，即使它在宿主机上是 3 号。在自管机器上，请在启动 Python 前选好有权使用的卡。CPU 用户不需要设置卡号。

在同一个终端继续。以下命令会下载源码和依赖。乐器脚本来自 FunASR 仓库，样例音频来自 Jev 仓库。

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

将 `JEV_CHECKPOINT` 指向完整 Tiny 快照。如果尚未下载，请在同一终端执行[上面的权重下载命令](#jev-cpu)。

## 生成第一份判断

继续使用上面的终端。示例使用[官方问题](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/choice.json)以及同一仓库自带的 `examples/audios/choice.wav`，不用上传音频、打开麦克风或开通推理服务。依赖、源码和完整快照齐备后，这一步可以断网运行。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python "$FUNASR_SOURCE/examples/qwen_audio_jev/classify_instrument.py" \
  --device "$JEV_DEVICE" --jev-source "$JEV_SOURCE" --checkpoint "$JEV_CHECKPOINT" --output decision.json
python -c 'import json; r=json.load(open("decision.json")); print(r["decision"]["answers"]["instrument_family"]["choice"])'
```

成功时进程返回 0，生成一个新的 JSON 文件。这里的 `key` 是录音请求标识 `instrument-demo`，`instrument_family` 是问题标识，`choice` 是候选列表中的一个字符串。官方示例在我们的 Tiny 验证中选了 `bass`（贝斯）；这是一个样例，不是对其他录音的准确率承诺。即使十个选项都不合适，选出一个也不能证明录音里真的有这种乐器。

同一份官方 Tiny 快照在 CPU（无可见 GPU）和单张 NVIDIA L20Z 上都返回了 `bass`。两次均在 x86-64 Linux 上断网运行，使用 Python 3.12.3、CUDA 构建的 PyTorch/TorchAudio 2.10.0 和 Transformers 5.3.0。本次只验证这段录音，不是准确率、速度或全新 CPU 软件包安装测试。

## 加载一次模型，依次运行 Choice、Noul 和 Score

可以先在线试用[说话人比对](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-speakers)或[语音质量评分](https://funaudiollm-qwen-audio-jev.hf.space/?demo=tiny-score)。想在本地同时试这两项和乐器分类，请在上面的 Tiny CPU 环境里运行以下命令。[三条请求](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/batch.jsonl)共用到仓库自带的四个 WAV 文件。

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

一次 CPU 实测中，Tiny 选出的乐器是 `bass`，判断两段录音来自同一说话人的概率约为 0.997，语音质量约为 4.13 分。读取 1 到 5 分量表的结果请用 `mapped_score`，原始 `score` 使用 0 到 4 的索引。仅凭说话人匹配概率无法确认身份。

使用支持批处理的 SDK 时，`batch_size=3` 会让 `infer_batch` 在同一个子进程里按序处理三条请求。该进程只加载一次权重，处理完这一批后退出。第四条请求会启动新进程。默认批大小为 1，或旧版 SDK 没有 `infer_batch` 时，每条请求各启动一个进程。任何一条失败都会抛出异常，不返回部分结果，也不会自动重试。

## 接到应用里

Choice 题如果需要候选说明，本指南使用的 SDK 接受名称到描述的对象，例如 `"criteria": {"zither": "plucked", "bass": null}`。序列化时请保留这个顺序；按键名排序会把 `bass` 移到第一项。纯名称数组并不等价：解析器会把名称本身当作描述。[新版 Jev 的记录数组写法](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/docs/input-output.md)可以同时保留顺序和描述，上面的原生 SDK 支持这种写法。

CPU 推理时向 `AutoModel` 显式传入 `device="cpu"` 并使用 Tiny 快照。如果旧版 SDK 只支持单卡，请更新 SDK。请求了不可用的 CUDA 设备不会自动改跑 CPU。两种设备的结果字段相同，概率值不保证逐位一致。

- SDK：`AutoModel(model="Qwen-Audio-Jev", jev_checkpoint=本地快照路径, device="cuda:0", disable_update=True)`。大小两个版本用同一注册名，差别在快照。本文使用官方推理程序，Transformers 版本范围由 Jev 依赖文件声明。完整模型的对应[权重版本](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev/tree/b75807fcec42050ab711902df7d75e9ecf4c0f95)须另行获准下载。
- `generate(input=request, key="instrument-demo", jev_base_dir=...)`：`request` 是字典而非音频 URL；示例中的 `audio` 是相对路径列表，基准是官方仓库的 `examples/`。只接受应用已获准读取的本地文件。用 `question_id` 取 `rows[0]["decision"]["answers"][question_id]`，不要读 ASR 的 `text`，也不要把模型答案当成操作授权。
- 多选用 `choice`，二元判断用 `noul`，有序量表用 `score`；各自的[请求示例](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/main/examples)定义选项和输出，不共用一个“置信度阈值”。仅 Tiny 支持文件上的逐步判断：每步 160 毫秒，末段不足一步须显式选择补齐。这不是实时麦克风服务。
- 生产应用应限制并发，并按请求保存成功或失败。不要把 Jev 配到语音转写 WebSocket 或 `/audio/transcriptions`。
- 要把结果对应到业务任务，调用 `generate(input=[request_a, request_b], key=["job-a", "job-b"], jev_base_dir=...)`。每行的 `row["key"]` 对应同位置的业务编号，与内部的 `question_id` 无关。每条请求传一个非空字符串；数量不符会在启动第一个 worker 前报错。不传 `key` 会自动生成编号；只传一个字符串会让各行共用该编号，不适合区分任务。
- 把 `decision.json` 写到**权重目录之外**的新路径。父目录须已存在、可写并支持硬链接（一般的 Linux 本地文件系统即可）。如果输出已存在、是悬空符号链接，或位于权重目录内，脚本会在推理前以状态码 2 退出。磁盘写满等写入错误不会留下一份只有半截的判断结果，也不会覆盖其他进程已写好的文件。
- 运行时失败返回非零，不消费输出。遇到 CUDA 可见卡数量错误，请在启动 Python **前**只暴露一张卡；快照不全，请核查导出文件，不要由 Agent 自动下载。OOM 先释放自己占用的显存或缩短输入，同样参数不循环重试。需要排错时才设置私有 `jev_work_dir`，不要公开其中的音频、中间结果或日志。

<a id="jev-vllm"></a>

## 使用 FunASR vLLM 分离式引擎

`AutoModelVLLM` 从完整的 Jev 或 Jev-Tiny 快照加载模型。FunASR 运行音频编码器与适配层，把音频和文本嵌入交给 vLLM 的 Qwen3.5 文本骨干，再取出决策位置的隐藏状态，计算 Choice、Noul 和 Score。

在 Linux 上准备 Git、Python 3.12、FFmpeg 和一张支持 BF16 的 NVIDIA GPU，再进入新目录。以下命令创建独立环境。请使用包含该引擎和 CLI 的 FunASR 版本。保留调度器分配的单卡可见范围，不要把卡号或 UUID 改成宿主机的 0 号卡。默认参考精度使用 IEEE FP32 矩阵乘法。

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

仅在单独环境复现参考 GPU 配置时，才在上面的 `pip install` 后加上 `-c "$JEV_SOURCE/requirements/vllm-reference.txt"`。

运行 `export JEV_CHECKPOINT=/绝对路径/jev-tiny`，将路径替换为上文准备好的完整 Tiny 快照。首次加载会逐分片提取文本权重。请在快照之外为缓存预留 Tiny 约 1.4 GiB 或完整版约 63.6 GiB，另加分词器和配置文件。默认缓存位于 `$XDG_CACHE_HOME/funasr/jev-backbone`，未设置 `XDG_CACHE_HOME` 时位于 `~/.cache/funasr/jev-backbone`。可通过构造参数 `backbone_cache_dir` 指定目录。

下面在同一引擎里运行两个官方请求，按输入顺序返回。首个请求的 `instrument_family` 是官方问题 ID，`choice` 是选中的乐器。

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

后续批次可以复用 `engine` 实例。`batch_size` 控制每批请求数，上限为 worker 的 `max_num_seqs`。Tiny 还支持按 160 毫秒返回一个决策的文件请求。也可以通过官方 CLI 用同一引擎运行 Choice 示例。

```bash
qwen-audio-jev --backend vllm --gpu-memory-utilization 0.30 --input "$JEV_SOURCE/examples/choice.json"
```

<a id="jev-live"></a>

### 实时送入 Jev-Tiny 波形

**语音助手该接话了吗？** 下面的示例每 160 毫秒检测一次人声。说话人可能只是在句中停顿。
[试听两段末尾都补了 512 毫秒静音的录音](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=zh)，猜猜谁已经说完。
[下载录音，在本机复测话轮检测](../../docs/turn_detection_zh.md)。
[用 Jev-Tiny 判断 LiveKit Agents 何时接话](../../docs/agent_integration_zh.md#livekit-agents)。

在 [Hugging Face 上试用 Jev-Tiny](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion) 时，选择文件或录音就会上传音频（0.1–30 秒）。
点击 **Check turn**，查看录音结束时说话人已经说完的概率。私密录音可[用本机 CPU 判断](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/tasks/turn_completion/README.md#try-your-own-wav-on-cpu)。

沿用上述默认 vLLM 环境。如需使用支持实时音频的 FunASR 源码，运行 `python -m pip install -e /path/to/FunASR` 和 `python -m pip check`。音频到达时，通过迭代器提供 16 kHz 单声道浮点波形。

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

每收齐 2,560 个样本返回一格决策。小包先缓存在会话中，尾包可显式补零，末格时间戳对应真实音频终点。每条录音使用独立会话，多个会话共用引擎时串行执行 GPU 调用。

native 引擎对每个声学窗口编码一次，随后将增长的因果文本前缀交给 vLLM pooling。上下文包含问题前缀，每格另占两个位置。BF16 概率及判定可能与参考实现或整文件批处理有差别，VAD 阈值和分数校准应使用实际部署路径验证。

单张 L20Z（81,559 MiB）验证时，Tiny 与完整版均使用 `max_model_len=2048`、`max_num_seqs=2`，`gpu_memory_utilization` 分别为 `0.30` 和 `0.88`。使用完整版时，请将 `JEV_CHECKPOINT` 指向对应快照，并调整显存配额。

默认 `jev_precision="reference"` 保留官方计算顺序。官方 9 个请求在单条和双请求批次中各覆盖 126 个决策位置，决策隐藏状态、三个头的原始 logits 和完整 JSON 都与参考实现一致。选择 `jev_precision="native"`（CLI 参数 `--vllm-precision native`）会使用优化算子，其 BF16 概率和分数可能随批次组成变化。两种模式共用缓存和请求格式。[GPU 对照测试](../../tests/test_qwen_audio_jev_vllm_precision.py)

<a id="jev-http"></a>

## 用上游 vLLM 处理完整录音

[vLLM #77316](https://github.com/vllm-project/vllm/pull/77316) 已将 Jev 和 Jev-Tiny 合入主分支。v0.36.0 尚未包含这项支持。若需要独立的 HTTP 服务，先在隔离环境中确认 `vllm[audio]` 已注册 `JevForAudioDecision`，再启动服务。

```sh
python -c 'from vllm import ModelRegistry; assert "JevForAudioDecision" in ModelRegistry.get_supported_archs(), "vLLM build lacks Jev"'
vllm serve FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --host 127.0.0.1 --max-model-len 8192
```

按[上游请求格式](https://github.com/vllm-project/vllm/blob/main/docs/models/structured_decisions_models.md#qwen-audio-jev)向 `/v1/systemone` 提交一段或两段录音。请求需要 `state`，默认角色可传 `null`，问题指令放在 `questions` 的每个问题里。此方式无需 FunASR 插件。需要 Python 批处理、现有 `AutoModelVLLM` 返回格式或 Tiny 逐包判断时，使用[分离式引擎](#jev-vllm)。

服务就绪后，在 [Jev 源码目录](https://github.com/QwenAudio/Qwen-Audio-Jev)中运行 `python examples/vllm_systemone.py`，即可用自带的四秒录音测试服务。
