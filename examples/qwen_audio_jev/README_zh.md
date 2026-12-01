# 用 FunASR 判断一段录音里的乐器

[English](README.md)

如需用自己的标注音频训练 Jev，可使用 [FunASR 微调配方](finetune/README.md)。

你拿到一段没有歌词的音乐，想给它加上“贝斯”或“吉他”这样的标签。转写模型回答的是“说了什么”，并不负责从一组乐器名中选一个。这里用 FunASR 的 Python 接口调用 **Qwen-Audio-Jev-Tiny**，让它从十个乐器类别中选一个，最后生成应用能读取的 `decision.json`。

**怎么选：** FunASR 是调用模型的工具包。要逐字稿，选适合语言和录音条件的 ASR 模型（如 Fun-ASR）；要转写及 SenseVoice 支持的语音、事件标签，看 [SenseVoice](https://github.com/QwenAudio/SenseVoice)；要按转写文字剪视频，看 [FunClip](https://github.com/modelscope/FunClip)。当**问题和允许的答案事先已知**时，再考虑 Jev。它既不回答自由聊天，也不返回逐字稿、说话人或事件的起止时间。

## 准备一次

需要 Linux、Git、Python 3.12、FFmpeg，以及一张空闲、支持 BF16 的 NVIDIA GPU。先用[官方说明](https://pytorch.org/get-started/locally/)准备能被当前 Python 导入、与驱动匹配的 CUDA 版 PyTorch 和 TorchAudio；不要在共享环境升级它们。下面假设你在新目录中使用 Bash，并已获准下载源码和依赖。FunASR 源码提供适配器，Jev 源码提供推理程序，**两者都不包含权重**。使用包含此示例的 FunASR 源码版本，不要用一次无版本约束的 PyPI 安装代替。

```bash
set -eu
git clone https://github.com/modelscope/FunASR.git
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git
export FUNASR_SOURCE="$PWD/FunASR" JEV_SOURCE="$PWD/Qwen-Audio-Jev"
git -C "$JEV_SOURCE" switch --detach d8b50fd5b5f68356b8e96b9e5b4386071ae21f39
export CUDA_VISIBLE_DEVICES=0  # 改成分配给你的那一张物理卡
python3.12 -c 'import torch, torchaudio; assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()'
python3.12 "$JEV_SOURCE/scripts/setup_hf.py" --venv "$PWD/.venv"
source "$PWD/.venv/bin/activate"
python -m pip install -e "$FUNASR_SOURCE" -r "$JEV_SOURCE/requirements/hf.txt"
python -m pip check
ffmpeg -version
```

已获准使用且本机已有完整 Tiny 快照时，设置 `export JEV_CHECKPOINT=/绝对路径/快照目录` 即可。否则，**仅在获准联网下载权重后**，在同一终端执行：

```bash
export JEV_CHECKPOINT="$PWD/weights/jev-tiny"
python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny", revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d", local_dir=os.environ["JEV_CHECKPOINT"])'
```

## 生成第一份判断

继续使用上面的终端。示例使用[官方问题](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/d8b50fd5b5f68356b8e96b9e5b4386071ae21f39/examples/choice.json)以及同一仓库自带的 `examples/audios/choice.wav`，不用上传音频、打开麦克风或开通推理服务。依赖、源码和完整快照齐备后，这一步可以断网运行。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python "$FUNASR_SOURCE/examples/qwen_audio_jev/classify_instrument.py" \
  --jev-source "$JEV_SOURCE" --checkpoint "$JEV_CHECKPOINT" --output decision.json
python -c 'import json; r=json.load(open("decision.json")); print(r["decision"]["answers"]["instrument_family"]["choice"])'
```

成功时进程返回 0，生成一个新的 JSON 文件。这里的 `key` 是录音请求标识 `instrument-demo`，`instrument_family` 是问题标识，`choice` 是候选列表中的一个字符串。官方示例在我们的 Tiny 验证中选了 `bass`（贝斯）；这是一个样例，不是对其他录音的准确率承诺。即使十个选项都不合适，选出一个也不能证明录音里真的有这种乐器。

验证范围：单张 NVIDIA L20Z、Python 3.12.3、已有依赖环境和核验过的上述 Tiny 快照，断网运行示例。没有把这次运行当作全新安装测试或性能基准。

## 接到应用里

- SDK：`AutoModel(model="Qwen-Audio-Jev", jev_checkpoint=本地快照路径, device="cuda:0", disable_update=True)`。大小两个版本用同一注册名，差别在快照。本文使用官方推理程序及其固定的 Transformers 5.3.0，不依赖 Transformers 原生集成 PR。完整模型的对应[权重版本](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev/tree/b75807fcec42050ab711902df7d75e9ecf4c0f95)须另行获准下载。
- `generate(input=request, key="instrument-demo", jev_base_dir=...)`：`request` 是字典而非音频 URL；示例中的 `audio` 是相对路径列表，基准是官方仓库的 `examples/`。只接受应用已获准读取的本地文件。用 `question_id` 取 `rows[0]["decision"]["answers"][question_id]`，不要读 ASR 的 `text`，也不要把模型答案当成操作授权。
- 多选用 `choice`，二元判断用 `noul`，有序量表用 `score`；各自的[请求示例](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/d8b50fd5b5f68356b8e96b9e5b4386071ae21f39/examples)定义选项和输出，不共用一个“置信度阈值”。仅 Tiny 支持文件上的逐步判断：每步 160 毫秒，末段不足一步须显式选择补齐。这不是实时麦克风服务。
- 适配器对每个请求启动一个本地子进程；列表按顺序处理，不是常驻批量服务。生产应用应限制并发，并按请求保存成功或失败；列表中一项失败，不会返回之前各项的部分结果。不要把 Jev 配到语音转写 WebSocket 或 `/audio/transcriptions`。
- 脚本的参数都是路径；输出文件必须不存在，其父目录须可写。缺少文件或输出已存在时先改正路径，参数检查退出 2；运行时失败返回非零，不消费输出。遇到 CUDA 可见卡数量错误，请在启动 Python **前**只暴露一张卡；快照不全，请核查导出文件，不要由 Agent 自动下载。OOM 先释放自己占用的显存或缩短输入，同样参数不循环重试。需要排错时才设置私有 `jev_work_dir`，不要公开其中的音频、中间结果或日志。
