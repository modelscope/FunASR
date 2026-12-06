# 用 FunASR 微调 Qwen-Audio-Jev

[English](README.md) · [用业务数据训练和评测](task-guide_zh.md)

这个示例训练 Jev-Tiny 判断一段音频是低音还是高音。FunASR 负责优化器、验证和断点保存，Jev 提供音频处理器、决策头和监督损失。用单张 GPU 和四段自动生成的 WAV 音频，可以依次跑通训练、续训、HF 导出和评分。

## 准备源码和权重

从包含这份配方的 FunASR 仓库根目录启动 Bash。Linux Python 环境需要 FFmpeg、版本匹配的 CUDA 版 PyTorch 和 torchaudio，以及一张支持 BF16 的 GPU。将 `JEV_CHECKPOINT` 改成本地完整 HF 快照的路径，里面应包含权重、分词器和前端文件。如果已有 Jev 源码，可直接把 `JEV_SOURCE` 指向该目录，并切换到下方版本。[官方 Tiny 权重](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)

```bash
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git ../Qwen-Audio-Jev
export JEV_SOURCE="$(cd ../Qwen-Audio-Jev && pwd)"
git -C "$JEV_SOURCE" switch --detach d26fb1c0de7ab24f44f146932f8ce49e627ba843
export JEV_CHECKPOINT=/absolute/path/to/Jev-Tiny-HF
export RECIPE="$PWD/examples/qwen_audio_jev/finetune"
export CUDA_VISIBLE_DEVICES=0
python -m pip install -e '.[train]' -r "$JEV_SOURCE/requirements/hf.txt" openai-whisper
```

## 校验数据

下面的命令都在同一 Bash 会话运行。生成器会为训练集和验证集各创建一段低音和一段高音，两组使用不同频率。训练器按每份清单所在目录解析音频路径。校验成功时会打印 `{"status": "VALID", "active_heads": ["choice"]}`。只想在 CPU 上校验清单时，可以省略 `--checkpoint`。传入权重目录还能检查模型版本是否支持清单中的请求。

```bash
mkdir -p runs
export WORK="$(mktemp -d "$PWD/runs/jev.XXXXXXXX")"
python "$RECIPE/make_smoke_data.py" "$WORK/data"
args=(--jev-source "$JEV_SOURCE" --checkpoint "$JEV_CHECKPOINT"
      --train "$WORK/data/train.jsonl" --validation "$WORK/data/validation.jsonl")
python "$RECIPE/train.py" "${args[@]}" --validate-only
```

## 训练、续训和导出

```bash
python "$RECIPE/train.py" "${args[@]}" --trainable heads --output "$WORK/run" --epochs 1
python "$RECIPE/train.py" "${args[@]}" --trainable heads --output "$WORK/run" --epochs 2 --resume
python "$RECIPE/export.py" --run "$WORK/run" --weights model.pt.best --output "$WORK/export"
```

`--epochs 2 --resume` 从上个已完成的 epoch 恢复模型和优化器，训练到第 2 个 epoch 便结束。请保留运行目录、原始权重、源码和清单。续训时沿用原路径、数据内容、种子、训练模式和优化器设置。

| 路径 | 用途 |
| --- | --- |
| `$WORK/run/config.yaml` | 查看基础权重、训练配置和清单指纹。 |
| `$WORK/run/model.pt` | 从最近完成的 epoch 继续训练。 |
| `$WORK/run/model.pt.best` | 导出验证损失最低的 checkpoint。 |
| `$WORK/export/` | 推理时加载这个完整 HF 目录。每次导出使用新目录。 |

## 对比原模型与导出模型

用相同的两段验证音频和相同的问题分别运行两个模型。官方评测脚本按录音 ID 写出预测，并为每个模型生成指标文件。再次运行时换一组新的输出文件名。

```bash
for tag in original tuned; do
  ckpt="$JEV_CHECKPOINT"
  if [[ "$tag" == tuned ]]; then ckpt="$WORK/export"; fi
  PYTHONPATH="$JEV_SOURCE/src" python "$JEV_SOURCE/benchmark/run.py" \
    --data "$WORK/data/validation.jsonl" --checkpoint "$ckpt" --output "$WORK/$tag.predictions.jsonl"
  PYTHONPATH="$JEV_SOURCE/src" python "$JEV_SOURCE/benchmark/evaluate.py" \
    --data "$WORK/data/validation.jsonl" --predictions "$WORK/$tag.predictions.jsonl" --output "$WORK/$tag.metrics.json"
done
```

对照两份 `.metrics.json` 里的 `records`、`accuracy` 和 `macro_f1`。用上方 Tiny 权重实测，两个模型均答对了这两段音频，准确率和宏平均 F1 均为 1.0。训练后每条预测的候选概率发生了变化。合成音频用于检验训练和导出流程。要衡量业务效果，请用留出说话人或录音的独立测试集。[标签格式、训练模式与任务指标](task-guide_zh.md)

## 遇到错误时

| 现象 | 排查方法 |
| --- | --- |
| `lacks the training helpers` | 核对 `JEV_SOURCE` 的版本。目录中应有 `src/qwen_audio_jev/training.py` 和 `data.py`。 |
| 报错指出清单某行、split 或 target | 打开报错行。按该清单的目录核对音频路径，再检查 split 及目标标签是否符合该问题的候选项或量表。 |
| `Cannot resume with changed …` | 恢复原输入和配置。若更换了训练数据或学习率，使用新运行目录。 |
| Base 的 `all` 模式超过显存容量 | 此配方使用单卡。按公开 Base 权重计算，仅打包专家参数的 BF16 权重、梯度和 AdamW 状态就至少需要 240 GiB。可以用 `heads` 或 `adaptor` 做部分参数微调，或在 Tiny 上做全参数训练。 |
