# 用 FunASR 微调 Qwen-Audio-Jev

[English](README.md) · [用业务数据训练和评测](task-guide_zh.md)

这个示例训练 Jev-Tiny 判断一段音频是低音还是高音。FunASR 负责优化器、验证和断点保存，Jev 提供音频处理器、决策头和监督损失。用 CPU 或单张 GPU 和四段自动生成的 WAV 音频，可以依次跑通训练、续训、HF 导出和评分。

ESC-10 示例用十类环境音微调 Choice 决策头。用第 1–3 折的 240 段录音训练，在第 4 折的 80 段录音上选择检查点，再用留出的第 5 折 80 段录音对比微调模型和原版 Tiny。[运行 Notebook](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/esc10.ipynb) · [下载微调权重](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10) · [试听五秒环境音](https://funaudiollm-qwen-audio-jev.hf.space/?demo=esc10-waves)，点击 **Classify sound**，查看模型能否识别出海浪声。

训练前先[在 CPU 上运行 Jev-Tiny](https://www.funasr.com/deploy/qwen-audio-jev.html)，用原始权重确认环境能读入音频。导出后，用同一组留出样本、问题 ID 和选项顺序比较两个模型。

<a id="jev-ms-swift"></a>

## 用 ms-swift 在 CPU 或单卡上微调三个决策头

[在 Colab 上用 CPU 训练并下载决策头](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/quickstart.ipynb)。选 CPU 运行时并运行全部单元格。听完样音后，训练两步，下载 Choice ZIP。打开[在线对比](https://huggingface.co/spaces/FunAudioLLM/Qwen-Audio-Jev?demo=portable-head)，上传 ZIP，再说一句 `up`、`down` 或 `go`。

本地运行请从**当前 Jev 仓库**开始，按[安装说明](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#install)准备环境和 `./jev-tiny`。在 Jev 根目录执行下面的 CPU 命令，输出目录须为新目录。

```bash
python finetune/ms_swift/train_cpu.py --model ./jev-tiny --output ./jev-sft
```

有[原生支持 BF16 的显卡](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#run-on-one-gpu)时，安装支持 CUDA 的 PyTorch，改用下面的命令。参数保持 float32，计算使用 BF16 混合精度。请保留调度器或容器分配的 GPU。如果自己管理多卡主机，请先[选择一张可用的卡](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/docs/environment.md#select-one-gpu)。第二个检查点位于 `jev-gpu/checkpoint-2`。

```bash
python finetune/ms_swift/train_cpu.py --device cuda --model ./jev-tiny --output ./jev-gpu
```

完整录音示例通过 ms-swift v4 的 `qwen_audio_jev` 插件和 `scoring` 同时训练 Choice、Noul、Score，冻结其余参数。内置的 `jev` 对应另一款模型。下方 FunASR 流程支持每 160 毫秒一次的流式监督，其固定的旧版 Jev 未包含此启动脚本。

默认保存两份各约 3.8 GB 的完整检查点，可用于续训。只需推理时[加上 `--portable`](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#save-small-inference-heads)。示例的三个头及描述文件合计约 151 KiB，推理仍需原来的 Tiny 底座（约 1.9 GB）。

[重载 `jev-sft/checkpoint-2`](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#reload-the-checkpoint)，检查 `answers.q1.choice` 是否为 `down`。六段样音只用来验证流程。评估准确率时请[换成自己的数据](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#use-your-own-data)，并单独预留测试集。完成监督微调后，还可以做 [RLCD 校准](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#calibrate-after-supervised-training)。

## 按标签选择训练任务

数据准备和评分脚本请使用各配方链接对应版本的 Jev 源码。这些示例都用 `--trainable heads` 训练，在验证集上选择 `model.pt.best`，再用同一批留出的录音对比原版 Tiny 和微调结果。

- **英文命令词 · Choice。** `target` 填命令词键名（如 `yes`）、表示其他词的 `unknown`，或表示背景声的 `silence`。训练和评测固定使用 `question_id=speech_command` 和同样的 12 类候选顺序。训练集和验证集按说话人分开，再用官方测试包的 4,890 段录音评测。原版答对 4,046 段，微调后答对 4,411 段。[数据准备、训练与评测](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/255d9a2663a9c6e9587661021b005d87ced508e2/finetune/speech_commands_zh.md) · [完整权重](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands) · [试听一个命令集以外的词](https://funaudiollm-qwen-audio-jev.hf.space/?demo=command-unknown)
- **CREMA-D 听众投票 · Noul。** 固定 `listener_vote` 问句，询问听众是否会觉得说话语气开心。`target` 填只听声音的听众中选择“开心”的比例。例如，`1070_TAI_HAP_XX` 有 7 人作答、3 人选开心，标签为 3/7。按演员划分数据。在 9 位留出演员的 128 段录音上，每段等权的均方误差分别为原版 Tiny 0.42363、训练集均值常数基线 0.02650、微调头 0.01578。另一个演员的 8 段演示录音上，常数基线误差更低。[数据准备、训练与评测](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/255d9a2663a9c6e9587661021b005d87ced508e2/finetune/crema_d.md) · [配合指定原版 Tiny 使用的 2,234 字节权重](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy) · [试听并对照八名听众的投票](https://funaudiollm-qwen-audio-jev.hf.space/?demo=listener-joy)
- **通话音质 · Score。** 训练目标为 `MOS - 1`，听评均分 4.25 对应目标 3.25。推理时把 `score_values` 设为 `[1, 2, 3, 4, 5]`，从 `answers.quality.mapped_score` 读取五分制评分。NISQA Live 用经通话链路传输的 1,020 段英语有声书录音训练 Score 层，另用 200 段验证录音选择检查点。德语测试集覆盖 8 位说话人和 58 种条件，包括 200 段实际通话和 32 段参照条件录音。在全部 232 段上，原版 Tiny 的平均绝对误差为 1.748，微调后为 0.438。用训练集 MOS 中位数预测时为 0.891，用训练集拟合的线性校准为 0.659。下载 `study/` 后，在其中运行 `python metrics.py` 即可复算误差。其他语言或通话链路需另做留出评测。[给录音打分](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live) · [复现训练与评测](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live/blob/44048dff53a161e25160577a0824bc8c2974e3dd/study/README.md)

## 准备源码和权重

使用 Bash 和 Python 3.10–3.12，从新的工作目录开始。如果已有包含这份配方的 FunASR 源码，请进入其根目录并跳过第一组命令。

```bash
git clone --depth 1 https://github.com/modelscope/FunASR.git
cd FunASR
```

获取训练器使用的 Jev 源码。如果已有下方版本的 Jev 源码，可直接将 `JEV_SOURCE` 设为其绝对路径。后续命令都在同一 Bash 会话中运行。

```bash
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git ../Qwen-Audio-Jev
export JEV_SOURCE="$(cd ../Qwen-Audio-Jev && pwd)"
git -C "$JEV_SOURCE" switch --detach 951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8
```

选择一种数据准备方式。可以生成下面的测试音，也可以直接用 CSV 里的六段录音、多题 ChatML 标注、Fun-ASR-Nano 索引或 Hugging Face 数据集。每组命令都会设置 `WORK` 和训练参数。

### 校验数据

安装训练依赖和下载权重之前，就可以在 CPU 上校验数据。生成器为训练集和验证集各创建一段低音和一段高音，两组使用不同频率。训练器按每份清单所在目录解析音频路径。校验成功会打印 `{"status": "VALID", "active_heads": ["choice"]}`。

```bash
export RECIPE="$PWD/examples/qwen_audio_jev/finetune"
mkdir -p runs
export WORK="$(mktemp -d "$PWD/runs/jev.XXXXXXXX")"
python "$RECIPE/make_smoke_data.py" "$WORK/data"
args=(--jev-source "$JEV_SOURCE" --train "$WORK/data/train.jsonl"
      --validation "$WORK/data/validation.jsonl")
python "$RECIPE/train.py" "${args[@]}" --validate-only
```

使用自己的通话录音训练前，可以先[检查重复录音和说话人](task-guide_zh.md#检查重复录音和说话人)。上面的 `VALID` 表示格式、标签、路径和划分 ID 检查通过。两段不同的录音仍然可能来自同一位用户。

如果只有一份训练数据，可以用 `wav.scp` 和 `--utt2spk` 或 Parquet 的说话人列，[按说话人留出验证集](task-guide_zh.md#从一份训练清单按说话人留出验证集)，再在 CPU 上检查两份清单。

### 用 CSV 里的六段录音训练

在 FunASR 根目录运行下面的命令。Jev 仓库已包含录音，无需下载数据集或模型权重就能校验。[训练表](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8/finetune/commands-train.csv)和[验证表](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8/finetune/commands-validation.csv)各有三位说话人，两个集合没有重复的说话人。每个集合都包含 `down`、`go`、`up` 各一段。

```bash
export RECIPE="$PWD/examples/qwen_audio_jev/finetune"
mkdir -p runs
export WORK="$(mktemp -d "$PWD/runs/jev-commands.XXXXXXXX")"
for split in train validation; do
    PYTHONPATH="$JEV_SOURCE/src" python "$JEV_SOURCE/benchmark/prepare.py" \
        --task speech_command --csv "$JEV_SOURCE/finetune/commands-$split.csv" \
        --split "$split" --output "$WORK/data/$split.jsonl"
done
args=(--jev-source "$JEV_SOURCE" --train "$WORK/data/train.jsonl"
      --validation "$WORK/data/validation.jsonl")
python "$RECIPE/train.py" "${args[@]}" --validate-only
```

看到 `VALID` 和 `choice` 后，在同一终端跳到“安装训练依赖并获取 Tiny 权重”。换成[自己的 CSV](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8/finetune/README.md#import-csv-data) 时，保留 `id,audio_0,target` 列，音频相对路径从 CSV 所在目录算起。

这三段验证录音只覆盖 12 个候选类别中的 3 个。实测原版和微调后都答对了三段，另外 9 类的 F1 计为零，因此宏平均 F1 为 0.25。这个例子只用来检查训练流程，无法判断微调是否提升了准确率。

### 从多题 ChatML 中选择训练问题

如果用旧版导入过多题数据，请从原始标注重新生成训练和验证清单。旧版可能只保留第一道题，改任务名也无法选中后面的题目。

例如，同一段录音既标了“说了哪个词”，又标了“说了几个词”。训练词数评分时，两个分区的 `questions` 和 `answers` 都用 `words` 作为题目编号。Score 的三个等级为 `["none", "one", "two or more"]` 时，一个词的目标值为 `1`。消息和音频字段见[完整 ChatML 示例](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8/finetune/README.md#select-a-question-from-labelled-chatml)。

把两份标注放在 FunASR 根目录下的 `annotations/train.jsonl` 和 `annotations/validation.jsonl`。音频路径相对各自的标注文件解析。同一说话人、同一段录音上的所有问题都要放在同一个分区。安装 FFmpeg 后，把下面的 `words` 换成你的题目编号。`--task` 用于命名数据集中的任务。

```bash
export RECIPE="$PWD/examples/qwen_audio_jev/finetune"
mkdir -p runs
export WORK="$(mktemp -d "$PWD/runs/jev-chatml.XXXXXXXX")"
QUESTION_ID=words
for split in train validation; do
    PYTHONPATH="$JEV_SOURCE/src" python "$JEV_SOURCE/benchmark/prepare.py" \
        --native "$PWD/annotations/$split.jsonl" --question-id "$QUESTION_ID" \
        --task word_count --split "$split" --output "$WORK/data/$split.jsonl" || break
done
args=(--jev-source "$JEV_SOURCE" --train "$WORK/data/train.jsonl"
      --validation "$WORK/data/validation.jsonl")
python "$RECIPE/train.py" "${args[@]}" --validate-only
```

本例应显示 `VALID` 和 `["score"]`，随后可直接安装训练依赖并获取 Tiny 权重。使用 `--trainable heads` 时，验证集必须覆盖至少一个参与训练的决策头。只用冻结的分类头验证，无法比较评分头在不同轮次的表现。校验只比较决策头类型，仍需核对题目、标签含义和候选项顺序。

### 复用 Fun-ASR-Nano 的录音索引

设置好 `JEV_SOURCE` 后，可以在 FunASR 根目录运行下面这段命令，直接用语音训练。示例读取 Nano 已发布的录音索引，按录音 ID 附上英语或中文标签。首次运行会下载 20 条训练录音和 10 条验证录音。两个集合中有相同的说话人，这个示例适合跑通训练流程。要评估对新说话人的泛化能力，请按说话人划分数据集。

```bash
export RECIPE="$PWD/examples/qwen_audio_jev/finetune"
mkdir -p runs
export WORK="$(mktemp -d "$PWD/runs/jev-nano.XXXXXXXX")"
nano="$PWD/examples/industrial_data_pretraining/fun_asr_nano/data"
labels="$RECIPE/nano_language"
prep=(--jev-source "$JEV_SOURCE" --request "$labels/request.json" --download-dir "$WORK/audio")
python "$RECIPE/prepare_scp.py" "${prep[@]}" --wav-scp "$nano/train_wav.scp" \
    --targets "$labels/train.targets" --split train --output "$WORK/data/train.jsonl"
python "$RECIPE/prepare_scp.py" "${prep[@]}" --wav-scp "$nano/val_wav.scp" \
    --targets "$labels/validation.targets" --split validation --output "$WORK/data/validation.jsonl"
args=(--jev-source "$JEV_SOURCE" --train "$WORK/data/train.jsonl"
      --validation "$WORK/data/validation.jsonl")
python "$RECIPE/train.py" "${args[@]}" --validate-only
```

在同一终端继续执行下面的 Tiny 权重下载和训练命令即可。使用自有数据时，每份录音索引每行填写 `ID 路径` 或 `ID URL`，标签文件每行填写 `ID 目标值`。各文件的 ID 集合须一致，行序可以不同。本地录音的相对路径从各自索引所在目录解析。全是本地文件时可省略 `--download-dir`，已有下载缓存时可指定其目录。每次转换都写入一份新清单。

双录音任务可传入 `--wav-scp reference.scp comparison.scp`，在请求中设置 `"audio_roles": ["reference", "comparison"]`，同一对录音使用相同的试验 ID。Choice 的目标值是完整候选名，Noul 接受 `[0, 1]` 范围内的概率，Score 接受从 `0` 到 `K-1` 的连续档位索引，其中 `K` 为档位数。固定类别的分类任务应在训练、验证和推理时复用同一份请求模板，保留候选顺序、描述和问题 ID。[示例请求和标签](nano_language)

### 导入 Hugging Face Audio 数据集

如果已下载的 Parquet 分片每行内嵌一段音频，可直接导入。准备一份训练和推理共用的 `request.json`，按推理时的顺序填写任务、问题和候选项，省略 `audio`。将命令中的 `id` 和 `label` 换成自己数据的顶层列名。音频列默认是 `audio`，可用 `--audio-column` 指定其他列。训练集、验证集分别传入各自的分片。

```bash
export RECIPE="$PWD/examples/qwen_audio_jev/finetune"
export WORK="$PWD/runs/jev-parquet"
python -m pip install pyarrow
prep=(--jev-source "$JEV_SOURCE" --id-column id --target-column label --request request.json)
python "$RECIPE/prepare_parquet.py" "${prep[@]}" --parquet data/train-*.parquet \
    --split train --output "$WORK/data/train.jsonl"
python "$RECIPE/prepare_parquet.py" "${prep[@]}" --parquet data/validation-*.parquet \
    --split validation --output "$WORK/data/validation.jsonl"
args=(--jev-source "$JEV_SOURCE" --train "$WORK/data/train.jsonl" --validation "$WORK/data/validation.jsonl")
python "$RECIPE/train.py" "${args[@]}" --validate-only
```

导入器逐字节保存原始音频，在清单旁生成 `train.jsonl.audio/` 或 `validation.jsonl.audio/`。移动清单时一并携带对应目录。数据中的原始音频文件名可以为空。导入器保留已有清单，失败后重新执行可复用已完整写入的音频。

要保留说话人编号，在上面的 `prep` 中加入 `--speaker-column caller`，把 `caller` 换成实际的顶层列名。支持非空字符串、整数，或各分片中名称能稳定标识说话人的 `ClassLabel`。程序会按每个分片的类别表解码后写入 `provenance.speaker_id`。省略该参数时不复制说话人信息。建议使用匿名代号，分享清单前检查内容。

Choice 会读取各分片的 Hugging Face `ClassLabel` 元数据，将编号还原为候选名称。例如 [MINDS-14 英语分片](https://huggingface.co/datasets/PolyAI/minds14/tree/40ce77cb32a384e4d50a568e1ec39ac804019d33/en-US) 对应 `--id-column path --target-column intent_class`，编号 11 表示 `joint_account`。纯文本标签需与候选名称一致，Noul 和 Score 沿用普通 Jev 清单的数值目标。如果音频列只存放路径，请使用上一节的录音索引。安装权重后可执行 `python "$RECIPE/train.py" "${args[@]}" --checkpoint "$JEV_CHECKPOINT" --check-inputs`，在训练前逐条解码检查。[Hugging Face Audio 格式](https://huggingface.co/docs/datasets/audio_load)

### 安装训练依赖并获取 Tiny 权重

Jev 训练优先使用 `PATH` 中的 FFmpeg。若环境中没有 FFmpeg 可执行文件，可运行 `python -m pip install imageio-ffmpeg` 安装可选解码器。请安装版本匹配的 PyTorch 和 torchaudio。Tiny 的决策头可以在 CPU 上以 FP32 训练。已有匹配版本时可跳过安装。在新的 Linux CPU 环境中可先安装以下两个包。

```bash
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

GPU 训练默认使用一张支持原生 BF16 的 CUDA 显卡，请为该环境安装匹配的 CUDA 版 PyTorch 和 torchaudio。两种环境都从 FunASR 根目录安装剩余依赖。

```bash
python -m pip install -e '.[train]' -r "$JEV_SOURCE/requirements/hf.txt" openai-whisper
python -m pip check
```

下载包含权重、分词器和前端文件的[官方 Tiny 快照](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)。Hub 会复用本地缓存。如果已备好该版本的完整快照，可将 `JEV_CHECKPOINT` 设为其绝对路径并跳过下载命令。

```bash
JEV_CHECKPOINT=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny", revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d"))')
```

在启动优化器前，校验权重目录以及模型版本与任务的兼容性。

```bash
export JEV_CHECKPOINT
args+=(--checkpoint "$JEV_CHECKPOINT")
python "$RECIPE/train.py" "${args[@]}" --validate-only
```

## 训练、续训和导出

在 CPU 上微调 Tiny 时，在同一终端选定设备。下文的训练、续训和评测命令都会读取这个变量。GPU 用户使用默认设备，保留调度器分配的单卡可见范围。

```bash
# Tiny CPU
export JEV_TRAIN_DEVICE=cpu
```

```bash
args+=(--device "${JEV_TRAIN_DEVICE:-cuda}")
python "$RECIPE/train.py" "${args[@]}" --trainable heads --output "$WORK/run" --epochs 1
python "$RECIPE/train.py" "${args[@]}" --trainable heads --output "$WORK/run" --epochs 2 --resume
python "$RECIPE/export.py" --run "$WORK/run" --weights model.pt.best --output "$WORK/export"
```

CPU 模式冻结 Tiny 的主干，只更新清单中出现的决策头。续训沿用同一设备模式，原生训练 checkpoint 保留 FP32 参数与优化器状态。完整推理目录与轻量头都按基座精度保存更新的参数，官方 Tiny 权重使用 BF16。很小的 FP32 更新可能被舍入，评测时请实际加载导出结果。

`--epochs 2 --resume` 从上个已完成的 epoch 恢复模型和优化器，训练到第 2 个 epoch 便结束。请保留运行目录、原始权重、源码和清单。续训时沿用原路径、数据内容、种子、训练模式和优化器设置。

| 路径 | 用途 |
| --- | --- |
| `$WORK/run/config.yaml` | 查看基础权重、训练配置和清单指纹。 |
| `$WORK/run/model.pt` | 从最近完成的 epoch 继续训练。 |
| `$WORK/run/model.pt.best` | 导出验证损失最低的 checkpoint。 |
| `$WORK/export/` | 推理时加载这个完整 HF 目录。每次导出使用新目录。 |

## 导出单个轻量决策头

使用 `--trainable heads` 并且只启用一个任务时，可以一起导出两个张量和一个 JSON 描述文件。Choice、Noul 和 Score 均支持此方式。下面使用前文训练得到的决策头对第一条验证录音打分。将请求写在清单所在的目录，即可沿用相对音频路径。

```bash
python "$RECIPE/export.py" --run "$WORK/run" --weights model.pt.best \
  --decision-head --output "$WORK/compact"
python - "$WORK/data/validation.jsonl" <<'PY'
import json
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
with manifest.open(encoding="utf-8") as source:
    request = json.loads(next(line for line in source if line.strip()))["request"]
with manifest.with_name("first-request.json").open("w", encoding="utf-8") as output:
    json.dump(request, output, ensure_ascii=False)
PY
PYTHONPATH="$JEV_SOURCE/src" python -m qwen_audio_jev.cli --gpus 0 \
  --checkpoint "$JEV_CHECKPOINT" --decision-head "$WORK/compact/decision-head.json" \
  --input "$WORK/data/first-request.json"
```

分发 `$WORK/compact` 中的两个文件时，请附上训练问句、问题 ID、选项顺序和原始基座版本。SDK 0.3.0 会对照本地 HF 基座核验。导出器仅读取基座的六个决策头张量，并核对未训练的两层与保存的 checkpoint 一致。混合任务、训练适配器或全模型，以及缺少 HF 导出回执的基座，请使用前文的完整导出。

新的单任务训练会在 `config.yaml` 中记录核验过的基座回执 SHA-256。旧训练还需要原始基座文件，并通过 `--base-receipt-sha256` 提供独立记录的训练版本对应回执哈希。训练指纹缺失或回执冲突会终止导出。如果原训练源码路径已不可用，`--jev-source` 可指向 SDK 0.3.0 源码。两个文件均通过 SDK 核验后才会发布到新目录。中断后可以使用原先尚未生成的目标路径重试。

## 在监督微调后校准概率

从已导出的监督微调权重开始，继续使用原有标签和监督掩码。`rlcd` 模式对每个问题只运行一次模型，混入 5% 的均匀探索后抽取 32 个决策。下例只训练决策头。学习率和训练轮数用独立验证集选择。[训练目标和标签约定](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/2379a53f6a5fdb6923d1a557ffa0df808fd963b3/finetune/README.md#calibrate-a-supervised-checkpoint)

```bash
rlcd=(--jev-source "$JEV_SOURCE" --checkpoint "$WORK/export" --objective rlcd --device "${JEV_TRAIN_DEVICE:-cuda}"
      --train "$WORK/data/train.jsonl" --validation "$WORK/data/validation.jsonl"
      --trainable heads --learning-rate 0.00005 --output "$WORK/rlcd")
python "$RECIPE/train.py" "${rlcd[@]}" --epochs 1
python "$RECIPE/train.py" "${rlcd[@]}" --epochs 2 --resume
python "$RECIPE/export.py" --run "$WORK/rlcd" --weights model.pt.best --output "$WORK/rlcd-export"
```

训练日志显示采样策略梯度损失，该值可以为负。验证按确定性的 Brier 差异选取 `model.pt.best`，Score 任务还计入归一化的有序概率误差。保留 RLCD 的运行目录即可恢复优化器并接续上次的采样序列。用同一批留出录音对比 SFT 和 RLCD 的导出模型。Choice 评测传入 `--choice-calibration` 后会同时报告准确率、Brier 和期望校准误差。

## 对比原模型与导出模型

用同一份验证清单里的录音和问题分别运行两个模型。官方评测脚本按录音 ID 写出预测，并为每个模型生成指标文件。再次运行时换一组新的输出文件名。

```bash
gpus=1
if [[ "${JEV_TRAIN_DEVICE:-cuda}" == cpu ]]; then gpus=0; fi
for tag in original tuned; do
  ckpt="$JEV_CHECKPOINT"
  if [[ "$tag" == tuned ]]; then ckpt="$WORK/export"; fi
  PYTHONPATH="$JEV_SOURCE/src" python "$JEV_SOURCE/benchmark/run.py" \
    --gpus "$gpus" --data "$WORK/data/validation.jsonl" --checkpoint "$ckpt" --output "$WORK/$tag.predictions.jsonl"
  PYTHONPATH="$JEV_SOURCE/src" python "$JEV_SOURCE/benchmark/evaluate.py" \
    --data "$WORK/data/validation.jsonl" --predictions "$WORK/$tag.predictions.jsonl" --output "$WORK/$tag.metrics.json"
done
```

Score 任务对照两份 `.metrics.json` 里的 `mae_normalized` 和 `rmse_normalized`。Choice 任务对照 `records`、`accuracy` 和 `macro_f1`。在合成测试音示例中，用上方 Tiny 权重实测，两个模型均答对了这两段音频，准确率和宏平均 F1 均为 1.0。训练后每条预测的候选概率发生了变化。合成音频用于检验训练和导出流程。要衡量业务效果，请用留出说话人或录音的独立测试集。[标签格式、训练模式与任务指标](task-guide_zh.md)

## 遇到错误时

| 现象 | 排查方法 |
| --- | --- |
| `lacks the training helpers` | 核对 `JEV_SOURCE` 的版本。目录中应有 `src/qwen_audio_jev/training.py` 和 `data.py`。 |
| 报错指出清单某行、split 或 target | 打开报错行。按该清单的目录核对音频路径，再检查 split 及目标标签是否符合该问题的候选项或量表。 |
| `Cannot resume with changed …` | 恢复原输入和配置。若更换了训练数据或学习率，使用新运行目录。 |
| Base 的 `all` 模式超过显存容量 | 此配方使用单卡。按公开 Base 权重计算，仅打包专家参数的 BF16 权重、梯度和 AdamW 状态就至少需要 240 GiB。可以用 `heads` 或 `adaptor` 做部分参数微调，或在 Tiny 上做全参数训练。 |
