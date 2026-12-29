# Finetune

「[简体中文](finetune_zh.md)」|「English」

## Requirements

Run the following commands from `examples/industrial_data_pretraining/fun_asr_nano`.

```
pip install "funasr>=1.3.26"
```

## Data Prepare

Data examples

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

Full ref to `data/train_example.jsonl`

Description：

- The content of systemis fixed as `You are a helpful assistant.`
- The content of userincludes the prompt and the path to the audio file (enclosed between `<|startofspeech|>!`and `<|endofspeech|>`).
  - The default prompts are `语音转写：`and `Speech transcription: `.
  - For corresponding languages, prompts can be combined, such as `语音转写成英文：`and `Transcribe speech into Chinese: `.
  - When the text annotation corresponding to the audio file contains no Arabic numerals or punctuation marks, you can use `语音转写，不进行文本规整：`and `Speech transcription without text normalization: `.
- The content of assistant corresponds to the text annotation of the audio file.
- speech_length: The number of fbank frames of the audio file (10ms per frame).
- text_length: The number of tokens in the annotation text of the audio file (encoded using `Qwen/Qwen3-0.6B`).

- `messages[2]["content"]`: transcription
- `speech_length`: number of fbank frames of the audio file
- `text_length`: number of tokens of the transcription (tokenized by `Qwen3-0.6B`)

We provide a data format conversion tool `scp2jsonl.py`, which can convert common speech recognition training data formats such as wav scp and transcription into the ChatML format.

`train_wav.scp`

```
BAC009S0764W0121 https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/BAC009S0764W0121.wav
BAC009S0916W0489 https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/BAC009S0916W0489.wav
```

`train_text.txt`

```
BAC009S0764W0121 甚至出现交易几乎停滞的情况
BAC009S0916W0489 湖北一公司以员工名义贷款数十员工负债千万
```

Use a unique utterance ID in the first column of each file. The two files must contain the same IDs. Row order may differ. Blank lines are ignored and the output follows the audio list. Conversion stops on duplicate or missing IDs, malformed rows, or unreadable audio. It replaces the JSONL only when every recording succeeds.

```
python tools/scp2jsonl.py \
  ++scp_file=data/train_wav.scp \
  ++transcript_file=data/train_text.txt \
  ++jsonl_file=data/train_custom.jsonl
```

## Finetune

Modify the `audio_encoder_conf.freeze`, `audio_adaptor_conf.freeze`, and `llm_conf.freeze` in `finetune.sh`.

Set the `freeze` parameter of the modules to be fine-tuned to false(by default, only the LLM is fine-tuned).

For more detailed parameters, refer to: [SenseVoice Model Training and Testing](https://github.com/modelscope/FunASR/blob/main/docs/tutorial/README.md#Model%20Training%20and%20Testing)

To train on your converted data, use the command below. For a separate validation set, convert it with the same tool and set `VAL_DATA` to its JSONL path. Both training scripts accept these variables and default to the bundled examples.

```bash
TRAIN_DATA="$PWD/data/train_custom.jsonl" bash finetune.sh
```

### Training-speed options

Two `llm_conf` keys, both off by default; `finetune.sh` turns them on.

**Availability:** These options were merged in [PR #3705](https://github.com/modelscope/FunASR/pull/3705)
after the PyPI `funasr==1.4.16` release and are not included in that wheel.
Use a source revision containing that change, with the package and recipe
from the same checkout. Record the Git revision and check `funasr.__file__`
to avoid running an older installed package with a newer recipe.

- `++llm_conf.torch_compile=true` runs the LLM decoder stack through `torch.compile(dynamic=True)` for inputs on a CUDA GPU (a CPU decoder and single-sequence batches stay eager); the first compiled step pays a one-time compile.
- `++llm_conf.sdpa_backends=[flash,efficient,math]` runs the LLM forward under `torch.nn.attention.sdpa_kernel` with these attention backends. The reported B200 (sm_100), PyTorch 2.11.0 / cuDNN 9.19 experiment observed slow cuDNN plan builds for new batch shapes. Backend selection and any benefit depend on the hardware, software, masks, and shapes; this is not a guarantee for all sm_90 / sm_100 workloads. The flags it sets are process-wide while the forward runs (restored on return), so a thread running attention concurrently in the same process sees the same selection; leave it unset when several models share one process.

**Validation scope:** The measurements in PR #3705 cover one B200, not
other GPUs, multi-GPU training, or DeepSpeed. Compare total training time
including the initial compilation, not only steady-state step time. The
contributor reported 23 of 6,128 numerical checks outside their preset
tolerances; similar final validation metrics do not establish numerical
equivalence. Validate loss, gradients, and task quality on your workload
before adopting either option. To isolate the backend change, set
`++llm_conf.torch_compile=false` in the recipe while evaluating
`sdpa_backends`; to retain the previous behavior, also remove the
`sdpa_backends` override and leave that key unset in the model config.

### Recommended Configuration

- For training data less than 1000 hours, it is recommended to fine-tune the audio_adaptor.
- For training data less than 5000 hours, it is recommended to fine-tune the audio_encoder and audio_adaptor.
- For training data greater than 10000 hours, it is recommended to perform full-parameter fine-tuning.

## LoRA Finetune

As an alternative to full-parameter / partial fine-tuning, you can LoRA-tune the
Qwen3-0.6B LLM (attaching adapters to its `q_proj` / `v_proj` linear layers):

```bash
TRAIN_DATA="$PWD/data/train_custom.jsonl" bash lora_finetune.sh
```

What it sets:

- `llm_conf.use_lora=true` — injects `LoRALinear` adapters into the target layers
  of the LLM (base weights shared and frozen, trainable `lora_A` / `lora_B` added).
- `lora_only=true` — freezes every non-LoRA parameter (audio encoder, adaptor and
  CTC decoder), so only the adapters train. Checkpoints still save the full state
  dict (base weights unchanged + adapter params), so you can resume or decode with
  the same `use_lora=true` config.
- `llm_conf.freeze=true` — keeps the LLM base weights frozen (redundant with
  `lora_only`, but explicit).

LoRA hyper-parameters live under `llm_conf.lora_conf` (defaults ship with the
model config): `r`, `lora_alpha`, `lora_dropout`, `target_modules`. Override them
on the command line, e.g.:

```
++llm_conf.lora_conf.r=32
```

To keep the audio encoder / adaptor **trainable** while LoRA-tweaking only the LLM
(a good middle ground for a few hundred hours of domain data), set
`lora_only=false`, `audio_encoder_conf.freeze=false` and
`audio_adaptor_conf.freeze=false`; the LLM base weights stay frozen via
`llm_conf.freeze=true`.

**Decoding / deployment:** the fine-tuned checkpoint works with `decode.py` below
without any merge step — the forward pass adds the adapter output on top of the
base weights. To fold the adapters into the base weights for a standalone
deployment checkpoint, compute `W' = W + (lora_alpha / r) * lora_B @ lora_A` for
each target module and drop the `lora_A` / `lora_B` keys.

## Model Evaluation

After model fine-tuning is completed, you can decode the model using the decode.py script:

```
python decode.py \
  ++model_dir=/path/to/finetuned \
  ++scp_file=data/val_wav.scp \
  ++output_file=output.txt
```

Install the scoring tools in the same environment. Each line in `data/val_text.txt`
and `output.txt` starts with an utterance ID followed by the transcript. Use the
same IDs in both files. The first column of `data/val_wav.scp` supplies the IDs
for `decode.py`.

Normalize both files before computing the error rate.

```bash
python -m pip install -r requirements-eval.txt
python tools/whisper_mix_normalize.py data/val_text.txt data/val_norm.txt
python tools/whisper_mix_normalize.py output.txt output_norm.txt
compute-wer data/val_norm.txt output_norm.txt cer.txt
tail -n8 cer.txt
```

For Japanese kana scoring, also install `pyopenjtalk-plus` and append `kana`
to both normalization commands. Then run the same `compute-wer` command.
