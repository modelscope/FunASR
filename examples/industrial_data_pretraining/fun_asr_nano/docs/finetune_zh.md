# 微调

「简体中文」|「[English](finetune.md)」

## 安装训练环境

先进入 `examples/industrial_data_pretraining/fun_asr_nano` 目录，再执行以下命令。

```
pip install "funasr>=1.3.26"
```

## 数据准备

数据格式需要包括如下几个字段：

```
head -n1 data/train_example.jsonl | jq

{
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    },
    {
      "role": "user",
      "content": "语音转写：<|startofspeech|>!https://modelscope.cn/datasets/FunAudioLLM/funasr-demo/resolve/master/audios/IT0011W0002.wav<|endofspeech|>"
    },
    {
      "role": "assistant",
      "content": "几点了？"
    }
  ],
  "speech_length": 145,
  "text_length": 3
}
```

详细可以参考：`data/train_example.jsonl`

数据准备细节介绍：

- system 的 content 固定为 `You are a helpful assistant.`
- user 的 content 包含了 prompt 和音频文件的路径（位于 `<|startofspeech|>!` 和 `<|endofspeech|>`之间）
  - prompt 默认为`语音转写：`和`Speech transcription: `
  - 可以结合对应的语种为`语音转写成英文：`和`Transcribe speech into Chinese: `
  - 当音频文件对应的文本标注不含阿拉伯数字或者标点符号时，可以使用`语音转写，不进行文本规整：`和 `Speech transcription without text normalization: `
- assistant 的 content 对应音频文件对应的文本标注
- speech_length：音频文件的 fbank 帧数（一帧 10ms）
- text_length：音频文件标注文本的 token 数 (用 `Qwen/Qwen3-0.6B` 编码)

我们提供了数据格式转换工具 `scp2jsonl.py`，可以将常见的语音识别训练数据格式 wav scp 和 transcription 转成 ChatML 格式。

`train_wav.scp`

左边为数据唯一 ID，需与 `train_text.txt` 中的 ID 一一对应 右边为音频文件的路径，格式如下

```
BAC009S0764W0121 https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/BAC009S0764W0121.wav
BAC009S0916W0489 https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/BAC009S0916W0489.wav
```

`train_text.txt`

左边为数据唯一 ID，需与 `train_wav.scp` 中的 ID 一一对应 右边为音频文件标注文本，格式如下：

```
BAC009S0764W0121 甚至出现交易几乎停滞的情况
BAC009S0916W0489 湖北一公司以员工名义贷款数十员工负债千万
```

两份清单首列的样本 ID 必须唯一且一一对应，行顺序可以不同。工具忽略空行，按音频清单顺序写入。如果 ID 重复或缺失、行格式错误，或音频无法读取，转换会报错。只有全部样本成功后才会替换目标 JSONL。

```
python tools/scp2jsonl.py \
  ++scp_file=data/train_wav.scp \
  ++transcript_file=data/train_text.txt \
  ++jsonl_file=data/train_custom.jsonl
```

## 启动训练

修改 `finetune.sh` 中的 `audio_encoder_conf.freeze`, `audio_adaptor_conf.freeze` 和 `llm_conf.freeze`。

将需要微调的模块 `freeze` 设置成 `false`（默认只微调 llm）。

更多参数细节参考：[SenseVoice 模型训练与测试](https://github.com/modelscope/FunASR/blob/main/docs/tutorial/README_zh.md#%E6%A8%A1%E5%9E%8B%E8%AE%AD%E7%BB%83%E4%B8%8E%E6%B5%8B%E8%AF%95)

使用下方命令训练刚转换的数据。若有独立验证集，可用相同方式转换，再通过 `VAL_DATA` 指定验证集 JSONL 的路径。两种微调方式均支持这两个变量。未设置时，默认使用仓库自带的训练和验证样例。

```bash
TRAIN_DATA="$PWD/data/train_custom.jsonl" bash finetune.sh
```

### 推荐配置

- 训练数据少于 1000 小时，建议微调 audio_adaptor
- 训练数据少于 5000 小时，建议微调 audio_encoder 和 audio_adaptor
- 训练数据大于 10000 小时，建议全量参数微调

## LoRA 微调

作为全量/部分微调的替代方案，可以对 Qwen3-0.6B LLM 做 LoRA 微调（在其
`q_proj` / `v_proj` 线性层上挂适配器）：

```bash
TRAIN_DATA="$PWD/data/train_custom.jsonl" bash lora_finetune.sh
```

关键参数说明：

- `llm_conf.use_lora=true` — 在 LLM 目标层注入 `LoRALinear` 适配器（基座权重共享并冻结，新增可训练的 `lora_A` / `lora_B`）。
- `lora_only=true` — 冻结所有非 LoRA 参数（音频编码器、适配器、CTC 解码器），只训练适配器。checkpoint 仍保存完整 state dict（基座权重不变 + 适配器参数），因此用相同的 `use_lora=true` 配置即可续训或解码。
- `llm_conf.freeze=true` — 保持 LLM 基座权重冻结（与 `lora_only` 重复，但更显式）。

LoRA 超参数位于 `llm_conf.lora_conf` 下（模型配置已自带默认值）：
`r`、`lora_alpha`、`lora_dropout`、`target_modules`。可在命令行覆盖，例如：

```
++llm_conf.lora_conf.r=32
```

如果希望在只对 LLM 做 LoRA 的同时**保持音频编码器/适配器可训练**（对数百小时领域数据是个不错的折中），
可设置 `lora_only=false`、`audio_encoder_conf.freeze=false`、`audio_adaptor_conf.freeze=false`；
LLM 基座权重仍通过 `llm_conf.freeze=true` 保持冻结。

**解码 / 部署：** 微调后的 checkpoint 可直接用下文的 `decode.py` 解码，无需合并步骤——
前向时在基座输出上叠加适配器输出。若要把适配器折叠进基座权重以得到独立部署的 checkpoint，
对每个目标模块计算 `W' = W + (lora_alpha / r) * lora_B @ lora_A`，并删除 `lora_A` / `lora_B` 键即可。

## 模型评测

当模型微调结束后，可以使用 decode.py 脚本对模型进行解码：

```
python decode.py \
  ++model_dir=/path/to/finetuned \
  ++scp_file=data/val_wav.scp \
  ++output_file=output.txt
```

在同一环境中安装评分工具。`data/val_text.txt` 和 `output.txt` 每行以语音 ID 开头，
后接转写文本。两个文件的 ID 应一一对应。`decode.py` 使用 `data/val_wav.scp`
第一列作为语音 ID。

先对标注和识别结果做归一化，再计算错误率。

```bash
python -m pip install -r requirements-eval.txt
python tools/whisper_mix_normalize.py data/val_text.txt data/val_norm.txt
python tools/whisper_mix_normalize.py output.txt output_norm.txt
compute-wer data/val_norm.txt output_norm.txt cer.txt
tail -n8 cer.txt
```

如需按日语假名评分，另行安装 `pyopenjtalk-plus`，并在两条归一化命令末尾都加上 `kana`。
随后运行相同的 `compute-wer` 命令。
