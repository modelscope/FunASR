# 用自己的音频微调和评估 Jev

[English](task-guide.md) · [先跑通微调示例](README_zh.md)

以客服业务为例，团队可能需要识别来电意图、核验说话人、评估通话音质，或在通话中逐段检测语音。先明确模型能从音频回答什么问题，再约定标签的含义。以下四个例子可用于训练过流式任务的 Jev-Tiny。完整版支持其中三个离线任务。

## 准备数据

把 `train.jsonl`、`validation.jsonl`、独立测试集清单和 `audio/` 放在同一目录下。每条记录中的相对音频路径从清单所在目录解析。**先按来电者、说话人或原始会话划分数据，再切片、做增强或构造音频对。** 核验样本的两段音频应来自同一数据划分，一通电话的不同片段和增强版本也应放在同一划分。不同划分使用不同样本 ID。给相同录音换一个 ID 仍会导致数据泄漏。

下面四条虚构的业务标注用于说明字段含义，独立于快速入门的演示数据。实际训练请替换为有权使用的录音及其真实标注。验证和测试使用相同字段，将 `split` 分别设为 `validation`、`test`。下文约定各任务的测试清单为 `test-intent.jsonl`、`test-speaker.jsonl`、`test-quality.jsonl`、`test-vad.jsonl`。

```jsonl
{"id":"intent-call034-turn2","task_id":"intent","split":"train","request":{"task":"choice","question":"What is the caller asking about in audio_0?","criteria":{"refund":"Return a payment","delivery":"Track a shipment","billing":"Explain a charge"},"audio":["audio/call034-turn2.wav"]},"target":"delivery","provenance":{"speaker_id":"caller-034"}}
{"id":"speaker-pair058","task_id":"speaker","split":"train","request":{"task":"noul","question":"Are audio_0 and audio_1 spoken by the same person?","audio_roles":["reference","comparison"],"audio":["audio/enroll058.wav","audio/call058.wav"]},"target":1,"provenance":{"speaker_id":"caller-058"}}
{"id":"quality-call062","task_id":"quality","split":"train","request":{"task":"score","question":"Rate the overall speech quality in audio_0.","criteria":["Bad","Poor","Fair","Good","Excellent"],"score_values":[1,2,3,4,5],"audio":["audio/call062.wav"]},"target":3.25,"provenance":{"speaker_id":"caller-062"}}
{"id":"vad-call071","task_id":"vad","split":"train","request":{"task":"noul","question":"Is speech active now?","streaming":true,"audio":["audio/call071.wav"]},"target":[-100,0,1,1],"supervision_mask":[0,1,1,1],"provenance":{"speaker_id":"caller-071"}}
```

- **来电意图。** 标签必须精确匹配候选键名，例如物流查询填 `delivery`。训练、验证、测试和上线时保持候选键名、定义与排列顺序一致。
- **说话人核验。** 此处 `1` 表示两段音频是同一个人说的。验证集和测试集都应包含同人对与异人对。训练允许 [0, 1] 的概率标签，默认二元评估器要求每个有效测试位置都使用硬标签 0 或 1。若标签是听众盲听的投票比例，可按[离线 Noul 评分配方](README_zh.md#按标签选择训练任务)向 Jev 评估器传入 `--noul-vote-baseline train.jsonl`。
- **通话音质。** 在五级量表上，听评员给出的平均 MOS 为 4.25。减去 1 得到原生目标 3.25，训练时第 3 级的权重为 0.75，第 4 级为 0.25，等级从零开始编号。
- **流式语音活动检测（VAD）。** 示例使用 16 kHz 单声道音频，共 10,240 个采样点，即 640 ms。四次决策的结束时间分别为 160、320、480、640 ms。若第一步标注不可靠，掩码可置 0，余下三步参与训练和评估。若保留不足 160 ms 的尾块，需设置 `pad_final_chunk=true`，并为尾块提供标签和掩码。

## 检查重复录音和说话人

如果要评估新用户的通话，先给每位说话人分配固定的匿名编号，在所有清单的每条记录中填写 `provenance.speaker_id`。同一位用户的不同通话使用相同编号。双音频样本中如果是两位不同的说话人，请同时写出两人的编号，例如 `["caller-058","caller-104"]`。

入门教程固定的训练版本早于这项可选检查。允许联网时，下载并解压一次 [Jev 源码 ZIP](https://codeload.github.com/QwenAudio/Qwen-Audio-Jev/zip/59e076811f4ae543ac0abeea0723515eae92af99)。把 `JEV_CHECKER` 设为解压后同时包含 `benchmark/` 和 `src/` 的目录绝对路径。训练用的 `JEV_SOURCE` 保持原版本。在 FunASR 根目录用 Bash 和 Python 3.10 或更高版本运行以下命令。检查只在本机 CPU 上读取文件，不上传录音，也不加载模型。

```bash
DATA="$PWD/support-data"
TASK=speaker
python "$JEV_CHECKER/benchmark/check_splits.py" \
  --train "$DATA/train.jsonl" --validation "$DATA/validation.jsonl" \
  --test "$DATA/test-$TASK.jsonl" --group-key speaker_id
```

把 `TASK` 改为 `intent`、`quality` 或 `vad` 可以检查对应的带标签测试清单。每次比较训练集、验证集与指定测试集的所有组合。还没有测试集时省略 `--test "$DATA/test-$TASK.jsonl"`。省略 `--group-key speaker_id` 时只检查样本 ID 和音频。

退出码 0 表示所选项目未检出重叠。退出码 1 时，查看 `comparisons` 里的 `affected_records` 和 `examples`。例如，验证集命中 `slot` 1、测试集命中 0，说明同一条录音在两组中换了位置。重新划分自己的数据时，应把该用户的录音放在同一个集合。退出码 2 表示输入有问题，例如缺少说话人编号。[检查范围与示例](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/59e076811f4ae543ac0abeea0723515eae92af99/finetune/check-splits.md#中文指南)

## 从一份训练清单按说话人留出验证集

只有训练录音时，可以使用这条路径。官方验证和测试数据请单独保留。按[入门教程](README_zh.md)设置 `JEV_SOURCE`，按上一节设置 `JEV_CHECKER`。以下命令只用 CPU，无需模型权重。在 FunASR 仓库根目录的 `calls/` 下准备四个文件，前三个索引中每条录音各占一行。

| 文件 | 示例 |
| --- | --- |
| `wav.scp` | `turn-17 audio/17.wav`，音频路径相对于索引 |
| `targets` | `turn-17 refund` |
| `utt2spk` | `turn-17 caller-03` |
| `request.json` | `{"task":"choice","question":"What does the caller need?","criteria":["billing","refund"]}` |

三个索引的录音 ID 必须一一对应，行序可以不同。每条录音对应一个不含空格的说话人代号。双音频任务给两个参数各传两份索引，例如 `--wav-scp ref.scp query.scp --utt2spk ref.spk query.spk`。程序按音频顺序将两人的编号写入 `provenance.speaker_id` 列表。省略 `--utt2spk` 时不写说话人信息。

将 140 换成期望的验证样本数，需小于总条数。开始时 `support-data/` 和 `calls/pool.jsonl` 都应尚不存在。划分后保留原音频。

```bash
RECIPE="$PWD/examples/qwen_audio_jev/finetune"
POOL="$PWD/calls"
DATA="$PWD/support-data"
python "$RECIPE/prepare_scp.py" --jev-source "$JEV_SOURCE" \
  --wav-scp "$POOL/wav.scp" --utt2spk "$POOL/utt2spk" \
  --request "$POOL/request.json" --targets "$POOL/targets" \
  --split train --output "$POOL/pool.jsonl" &&
python "$JEV_CHECKER/benchmark/split_train.py" --train "$POOL/pool.jsonl" \
  --group-key speaker_id --validation-size 140 --seed 42 --out-dir "$DATA" &&
python "$JEV_CHECKER/benchmark/check_splits.py" --group-key speaker_id \
  --train "$DATA/train.jsonl" --validation "$DATA/validation.jsonl" &&
python "$RECIPE/train.py" --jev-source "$JEV_SOURCE" --validate-only \
  --train "$DATA/train.jsonl" --validation "$DATA/validation.jsonl"
```

用 Parquet 时，将训练分片放在 `calls/` 下，先按[入门教程](README_zh.md)安装 PyArrow。只将上面的 `prepare_scp.py` 命令换成下面这条，保留后续的划分和检查步骤。

```bash
python "$RECIPE/prepare_parquet.py" --jev-source "$JEV_SOURCE" \
  --parquet "$POOL"/part-*.parquet --id-column id --target-column label \
  --speaker-column caller --request "$POOL/request.json" \
  --split train --output "$POOL/pool.jsonl"
```

预期先看到 `NO_OVERLAP_DETECTED`，再看到 `VALID`。训练前核对实际条数和类别分布。共用说话人或音频的样本会分在一起，间接相连的样本也算，因此实际条数可能与目标不同。如果所有样本都连在一起，需要补充独立录音。同一位说话人可能说出不同的词，示例允许每组有多种标签。[分组规则和可选的 Choice 分层](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/59e076811f4ae543ac0abeea0723515eae92af99/finetune/check-splits.md#中文指南)

以 [Speech Commands 训练子集](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/59e076811f4ae543ac0abeea0723515eae92af99/finetune/speech_commands_zh.md)为例，去掉 64 条合成的静音样本后，剩下 538 位说话人的 704 段语音。按原清单顺序读取这批语音，用 Python 3.12 的 `random.Random(42).shuffle` 打乱再取最后 140 条做验证，两个集合会有 50 位相同的说话人，涉及 54 条验证样本。用上面两种格式分别导入再分组，得到完全相同的 564 条训练样本和 140 条验证样本，分别来自 436 人和 102 人，双方没有共同的说话人。这里只比较数据划分，正式评估保留原始验证集和测试集。

## 训练并导出

| `--trainable` | 更新范围 | 适用场景 |
| --- | --- | --- |
| `heads` | 训练数据用到的决策头 | 先为新标签或新问题建立微调基线。 |
| `adaptor` | 上述决策头和音频适配器 | 业务录音与原始音频领域差异较大时，可与只训练决策头的结果比较。 |
| `all` | 全部模型参数均可训练 | 可先用 Tiny 做全参数实验，选用 Base 前需核对显存。 |

默认每条录音更新一次，使用 AdamW，学习率为 `--learning-rate 0.0001`，梯度范数上限为 1。默认 `--seq-length 8192`，可选值为 2048、4096、8192。比较训练模式时使用同一验证集。

按[微调说明](README_zh.md)准备运行环境和指定版本的公开 Jev 源码。在 FunASR 仓库根目录执行以下命令，`JEV_SOURCE` 指向源码目录，`JEV_CHECKPOINT` 指向本地预训练权重，两个变量均使用绝对路径。示例只更新训练数据用到的决策头，并导出验证损失最低的检查点。

```bash
RECIPE="$PWD/examples/qwen_audio_jev/finetune"
DATA="$PWD/support-data"
WORK="$PWD/runs/support-heads-v1"
args=(--jev-source "$JEV_SOURCE" --checkpoint "$JEV_CHECKPOINT"
      --train "$DATA/train.jsonl" --validation "$DATA/validation.jsonl")
python "$RECIPE/train.py" "${args[@]}" --check-inputs
python "$RECIPE/train.py" "${args[@]}" --output "$WORK/run" --trainable heads --epochs 3
python "$RECIPE/export.py" --run "$WORK/run" --weights model.pt.best --output "$WORK/export"
```

安装训练依赖后，`--check-inputs` 会在 CPU 上使用实际检查点的分词器和音频前端，逐条解码并打包训练集与验证集，输出每个集合的最长输入 token 数和打包的判断数（包含被掩码的流式窗口）。检查与训练应使用相同的 `--seq-length`。参考录音和对比录音共用一段上下文，两段各自能放下的录音合在一起可能超出长度限制。安装依赖前可用轻量的 `--validate-only` 检查路径和标签。

训练双音频 Score 时，设置 `audio_roles=["reference","comparison"]`，按顺序附上两段录音，在问题中说明要比较哪个属性。例如，音量等级为 `["much quieter","similar","much louder"]` 时，目标值 `1.5` 将权重平分给后两个等级。

## 在独立测试集上比较

用相同的测试清单、问题和候选顺序分别评估预训练权重和导出的微调权重。官方评估器每次只接受一种决策头和一种流式模式。按业务任务分别建清单，也方便定位哪些任务受益。下例评估来电意图。将 `TASK` 改为 `speaker`、`quality` 或 `vad` 即可使用相应清单。每轮使用新的报告目录。

若在 CPU 上评估 Tiny，请先按[原生 CPU 环境说明](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/dc8282335ed561a653f3aa175999f0297117f698/docs/environment.md#run-jev-tiny-on-cpu)安装依赖，再在运行下方评测命令之前执行这段可选配置。批量评测代码会检出到独立目录，训练代码仍使用教程固定的版本。默认的单 GPU 评测可跳过这段配置。

```bash
JEV_CPU_EVAL_SOURCE=$(mktemp -d "$WORK/jev-cpu-eval.XXXXXXXX")
git -C "$JEV_SOURCE" fetch --depth 1 origin dc8282335ed561a653f3aa175999f0297117f698 &&
  git -C "$JEV_SOURCE" worktree add --detach "$JEV_CPU_EVAL_SOURCE" dc8282335ed561a653f3aa175999f0297117f698
```

```bash
eval_source=${JEV_CPU_EVAL_SOURCE:-$JEV_SOURCE}
eval_args=()
if [[ -n "${JEV_CPU_EVAL_SOURCE:-}" ]]; then eval_args=(--gpus 0); fi
export PYTHONPATH="$eval_source/src"
TASK=intent
TEST="$DATA/test-$TASK.jsonl"
mkdir -p "$WORK/reports"
REPORT="$(mktemp -d "$WORK/reports/$TASK.XXXXXXXX")"
python "$eval_source/benchmark/run.py" --data "$TEST" --validate-only
evaluate_checkpoint() {
  local name=$1 checkpoint=$2
  python "$eval_source/benchmark/run.py" "${eval_args[@]}" --data "$TEST" --checkpoint "$checkpoint" \
    --output "$REPORT/$name.jsonl" &&
  python "$eval_source/benchmark/evaluate.py" --data "$TEST" \
    --predictions "$REPORT/$name.jsonl" --output "$REPORT/$name.metrics.json"
}
evaluate_checkpoint pretrained "$JEV_CHECKPOINT" && evaluate_checkpoint tuned "$WORK/export"
```

先确认两份指标文件中的 `data_sha256`、`records` 和 `decisions` 均一致。评估器按 ID 匹配预测，缺失、重复或多余的 ID 都会报错。流式任务的 `decisions` 统计所有掩码有效的时间步，因此较长录音可能在总体指标中占更大权重。

| 业务任务 | 如何解读测试指标 |
| --- | --- |
| 来电意图 | 比较准确率和宏平均 F1。所有样本的候选集合一致时才有宏平均 F1。结合 `gold_class_counts` 查看罕见类别的测试样本数。 |
| 说话人核验 | 召回率衡量同人对被正确接受的比例，F1 综合精确率和召回率。默认阈值为 0.5，也可先在验证集上选定阈值，再用 `evaluate.py --threshold` 将该阈值固定用于测试。ROC-AUC 和等错误率（EER）都需要正负两类标签。 |
| 通话音质 | 比较 `mae_normalized` 和 `rmse_normalized`。计算时原生预测和目标都除以 K−1。对固定的五分 MOS 量表，归一化 MAE 0.10 相当于平均绝对误差 0.40 个 MOS 分。 |
| 流式 VAD | 比较有效时间步上的 F1 和召回率。静音占比较高时，结合这两项和准确率判断真正的语音是否被检出。 |

保留预测 JSONL、对应的 `.run.json` 运行记录和指标 JSON，以便追踪本次测试使用的清单与权重。已发表数据集的评测协议和更多任务定义见[官方评测指南](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/d26fb1c0de7ab24f44f146932f8ce49e627ba843/benchmark/README.md)和[任务目录](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/d26fb1c0de7ab24f44f146932f8ce49e627ba843/examples/TASKS.md)。
