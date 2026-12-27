# Fine-tune Qwen-Audio-Jev with FunASR

[简体中文](README_zh.md) · [Train and evaluate on your own data](task-guide.md)

Train Jev-Tiny to answer “Is this a low or high tone?” FunASR runs the optimizer, validation and checkpointing. Jev supplies the audio processor, decision heads and supervised loss. This walkthrough takes four generated WAV files through training, resume, HF export and scoring on a CPU or one BF16 GPU.

The ESC-10 example uses the Choice head to classify ten environmental sounds. It trains on 240 clips from folds 1–3, selects the checkpoint on 80 clips from fold 4, and compares it with the original Tiny on 80 held-out clips from fold 5. [Run the notebook](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/esc10.ipynb) · [Download the trained checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-ESC10) · [Listen to a five-second recording](https://funaudiollm-qwen-audio-jev.hf.space/?demo=esc10-waves) and select **Classify sound** to see if the model recognizes sea waves.

Before training, [check Jev-Tiny on CPU](https://www.funasr.com/en/deploy/qwen-audio-jev.html) with the original checkpoint. After export, compare both models on the same held-out clips, question IDs and option order.

<a id="jev-ms-swift"></a>

## Train three heads with ms-swift on CPU or one GPU

[Train on CPU in Colab and download the head](https://colab.research.google.com/github/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/quickstart.ipynb). Select a CPU runtime and run all cells. Listen to the clip, train for two steps and download the Choice ZIP. Upload it to the [head comparison](https://huggingface.co/spaces/FunAudioLLM/Qwen-Audio-Jev?demo=portable-head) and record “up”, “down” or “go”.

To run locally, follow the [setup steps](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#install) in the **current Jev repository**. For CPU training, run this command from its root with Tiny in `./jev-tiny` and a new output directory.

```bash
python finetune/ms_swift/train_cpu.py --model ./jev-tiny --output ./jev-sft
```

For [one GPU with native BF16 support](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#run-on-one-gpu), install CUDA-enabled PyTorch and use this command instead. It keeps the weights in float32 and uses BF16 mixed precision. Keep the GPU assigned by your scheduler or container. If several GPUs are visible on your own machine, [select one](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/docs/environment.md#select-one-gpu) before launching. The second checkpoint will be in `jev-gpu/checkpoint-2`.

```bash
python finetune/ms_swift/train_cpu.py --device cuda --model ./jev-tiny --output ./jev-gpu
```

The ms-swift v4 plugin trains Choice, Noul and Score on complete recordings with `qwen_audio_jev` and `scoring`. Other parameters stay frozen. The built-in `jev` selects a different model. For streaming supervision every 160 ms, use the FunASR recipe below. Its older Jev checkout predates this launcher.

The default saves two resumable checkpoints of about 3.8 GB each. For inference, [add `--portable`](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#save-small-inference-heads). The three sample heads and descriptors total about 151 KiB and require the original Tiny base (about 1.9 GB).

[Reload `jev-sft/checkpoint-2`](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#reload-the-checkpoint) and look for `down` in `answers.q1.choice`. The six recordings check the training workflow. To measure accuracy, [use your own data](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#use-your-own-data) with a separate test set. [RLCD calibration](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/finetune/ms_swift/README.md#calibrate-after-supervised-training) is optional.

## Choose a training target

Use the Jev revision linked in each recipe for its data preparation and scoring scripts. These examples train with `--trainable heads`, select `model.pt.best` on validation data and evaluate it alongside the original Tiny on the same held-out recordings.

- **English commands · Choice.** Set `target` to a command key such as `yes`, to `unknown` for other words or to `silence` for background. Keep `question_id=speech_command` and the order of all 12 candidates fixed. Train and validate on separate speakers, then use the official 4,890-clip test archive. The original answered 4,046 correctly and the fitted checkpoint answered 4,411. [Prepare, train and score](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/255d9a2663a9c6e9587661021b005d87ced508e2/finetune/speech_commands.md) · [Full checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-Speech-Commands) · [Try an out-of-vocabulary word](https://funaudiollm-qwen-audio-jev.hf.space/?demo=command-unknown)
- **CREMA-D listener votes · Noul.** For the fixed `listener_vote` question about happy delivery, set `target` to the happy-vote fraction among audio-only responses. For example, listeners gave `1070_TAI_HAP_XX` three happy votes out of seven, so its target is 3/7. Split by actor. On 128 clips from nine held-out actors, clip-equal mean squared error was 0.42363 for original Tiny, 0.02650 for the constant training-set mean and 0.01578 for the fitted head. The constant had lower error on a separate eight-clip demo. [Prepare, train and score](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/255d9a2663a9c6e9587661021b005d87ced508e2/finetune/crema_d.md) · [2,234-byte head for the pinned original Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-CREMA-D-Listener-Joy) · [Compare both heads with eight listeners](https://funaudiollm-qwen-audio-jev.hf.space/?demo=listener-joy)
- **Call quality · Score.** Train on `target = MOS - 1` (a listener mean of 4.25 gives 3.25) and set `score_values` to `[1, 2, 3, 4, 5]` to read `answers.quality.mapped_score` in MOS points. The NISQA Live study fitted the Score head on 1,020 English audiobook clips transmitted over calls and selected its checkpoint on 200 validation clips. The German test set has 200 call recordings and 32 reference-condition clips from eight speakers across 58 conditions. Mean absolute error on all 232 clips was 1.748 for original Tiny, 0.438 for the tuned head, 0.891 for the training median and 0.659 for linear recalibration fitted on the training set. Run `python metrics.py` inside the downloaded `study/` directory to recompute the errors. Evaluate other languages or call channels on a separate holdout. [Score a recording](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live) · [Reproduce the training and evaluation](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live/blob/44048dff53a161e25160577a0824bc8c2974e3dd/study/README.md)

## Set up the two repositories and weights

Use Bash and Python 3.10–3.12. Start in a new working directory. If you already have a FunASR checkout with this recipe, start in its root and skip the first block.

```bash
git clone --depth 1 https://github.com/modelscope/FunASR.git
cd FunASR
```

Get the Jev source used by the trainer. You can also set `JEV_SOURCE` to an existing checkout at the revision below. Run the remaining blocks in the same shell.

```bash
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git ../Qwen-Audio-Jev
export JEV_SOURCE="$(cd ../Qwen-Audio-Jev && pwd)"
git -C "$JEV_SOURCE" switch --detach 951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8
```

Choose one data preparation block. Generate the tones below, or start with the six recordings in CSV, labelled ChatML, Fun-ASR-Nano indexes or a Hugging Face dataset. Each block sets `WORK` and training arguments.

### Validate the data

The following CPU check runs before installing training dependencies or downloading weights. The generator creates one low and one high tone in each split, with different frequencies across splits. The trainer resolves audio paths relative to each manifest. Expect `{"status": "VALID", "active_heads": ["choice"]}`.

```bash
export RECIPE="$PWD/examples/qwen_audio_jev/finetune"
mkdir -p runs
export WORK="$(mktemp -d "$PWD/runs/jev.XXXXXXXX")"
python "$RECIPE/make_smoke_data.py" "$WORK/data"
args=(--jev-source "$JEV_SOURCE" --train "$WORK/data/train.jsonl"
      --validation "$WORK/data/validation.jsonl")
python "$RECIPE/train.py" "${args[@]}" --validate-only
```

Before training on your own calls, [check for shared audio and speakers](task-guide.md#check-for-shared-recordings-and-speakers). The `VALID` result above checks the schema, labels, paths and split IDs. Two different clips can still come from the same caller.

If you have only a training pool, [hold out complete speakers](task-guide.md#hold-out-speakers-from-one-training-pool) using `wav.scp` with `--utt2spk` or a Parquet speaker column. The example generates both manifests before the CPU check.

### Train on six recordings from CSV

Run this block from the FunASR root. The Jev checkout includes the audio, so validation needs no dataset or model download. The [training CSV](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8/finetune/commands-train.csv) and [validation CSV](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8/finetune/commands-validation.csv) each contain one recording of `down`, `go` and `up`. Each recording has a different speaker.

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

Once you see `VALID` and `choice`, skip to “Install training dependencies and get the Tiny checkpoint” in the same shell. For [your own CSV](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8/finetune/README.md#import-csv-data), keep the `id,audio_0,target` columns. Relative audio paths start at the CSV directory.

The validation clips cover only three of the 12 possible classes. Both checkpoints got all three right in our run. The nine absent classes each count as zero F1, giving a macro-F1 of 0.25. Use this example to check the workflow. Measuring an improvement requires a separate test set.

### Select a question from multi-question ChatML

If you imported multi-question data with an older reader, rebuild both manifests from the original labels. It could keep only the first question even when you gave the task a different name.

For example, each recording might have a word classification and a word count. To train the count, use the same key `words` in `questions` and `answers` in both splits. With Score levels `["none", "one", "two or more"]`, one word has target `1`. See the [complete ChatML example](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/951c24d9e3ee7ff4ab3aec2007a37af77a20f3f8/finetune/README.md#select-a-question-from-labelled-chatml) for the message and audio fields.

Place your labelled files in `annotations/train.jsonl` and `annotations/validation.jsonl` under the FunASR root. Recording paths are relative to each input file. Keep each speaker and all questions about a recording in one split. Install FFmpeg and replace `words` with your question ID. The `--task` argument names the dataset task.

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

Expect `VALID` and `["score"]` for this example. Continue with the Tiny installation below. With `--trainable heads`, validation must exercise at least one head you train. A frozen classifier alone cannot tell which scoring checkpoint is better. This check compares head types only. Check the question, label meanings and candidate order yourself.

### Use existing Fun-ASR-Nano recordings

To train on speech, run this block in the FunASR root after setting `JEV_SOURCE`. It reads the published Nano recording indexes and attaches an English or Chinese label to each utterance. It downloads 20 training clips and 10 validation clips on the first run. Some speakers occur in both splits. Use the example to exercise training and use speaker-disjoint splits to measure generalization to new speakers.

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

Continue with the Tiny checkpoint and training commands below in the same shell. For your own data, supply one `ID path` or `ID URL` per line in each audio index and one `ID target` per line in the label file. IDs must match across files and may appear in different orders. Local paths resolve from each index’s directory. Omit `--download-dir` for local files or point it to an existing cache to reuse downloads. Each conversion writes a new manifest.

For paired recordings, pass `--wav-scp reference.scp comparison.scp` and set `"audio_roles": ["reference", "comparison"]` in the request. Both entries for a pair share its trial ID. Choice targets are exact candidate names, Noul accepts probabilities in `[0, 1]`, and Score accepts fractional level indices from `0` through `K-1` for `K` levels. For a fixed classifier, reuse the same request template for training, validation and inference, including candidate order, descriptions and question ID. [Example request and labels](nano_language)

### Import a Hugging Face Audio dataset

Use this route for downloaded Parquet shards with one embedded recording per row. Prepare a shared Jev `request.json` containing your task, question and criteria in inference order, omitting `audio`. In the commands below, replace `id` and `label` with your top-level column names. Use `--audio-column` if the recording column is named something other than `audio`. Supply your training and validation shards separately.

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

The importer copies the original encoded bytes beside each manifest, into `train.jsonl.audio/` or `validation.jsonl.audio/`. Keep that directory with the JSONL when moving the split. The source filename can be missing. Existing manifests are preserved. After a failed conversion, a retry can reuse complete audio files.

To keep speaker IDs, add `--speaker-column caller` to `prep` above, replacing `caller` with your top-level column name. Use nonempty strings, integers or a `ClassLabel` whose names identify speakers across shards. Each shard's class names are decoded before writing `provenance.speaker_id`. Without this flag no speaker metadata is copied. Use pseudonymous IDs and check the resulting files before sharing.

For Choice, a Hugging Face `ClassLabel` maps through the names in each shard's metadata. For example, [MINDS-14 en-US](https://huggingface.co/datasets/PolyAI/minds14/tree/40ce77cb32a384e4d50a568e1ec39ac804019d33/en-US) uses `--id-column path --target-column intent_class`; index 11 means `joint_account`. Plain text labels must already match a criterion. Noul and Score accept the same numeric targets as other Jev manifests. For path-only audio, use the recording indexes above. Once the checkpoint is installed, run `python "$RECIPE/train.py" "${args[@]}" --checkpoint "$JEV_CHECKPOINT" --check-inputs` to decode the recordings before training. [Hugging Face Audio features](https://huggingface.co/docs/datasets/audio_load)

### Install training dependencies and get the Tiny checkpoint

The Jev trainer uses FFmpeg from `PATH`. If your environment has no FFmpeg executable, install the optional binary with `python -m pip install imageio-ffmpeg`. Install matching PyTorch and torchaudio builds. If your environment already has a compatible pair, skip the wheel installation. For Tiny on CPU, set `JEV_TRAIN_DEVICE=cpu`. In a fresh Linux CPU environment, run the following commands.

```bash
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
export JEV_TRAIN_DEVICE=cpu
```

On macOS, install both packages from the default Python package index and set `JEV_TRAIN_DEVICE=cpu`. For a GPU run on Linux, install the CUDA pair for the available BF16-capable GPU and keep the GPU allocation from your scheduler. The trainer defaults to CUDA. Then install the shared dependencies.

```bash
python -m pip install -e '.[train]' -r "$JEV_SOURCE/requirements/hf.txt" openai-whisper
python -m pip check
```

Download the complete [official Tiny snapshot](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d). The Hub reuses files in its local cache. If you already have the complete snapshot at this revision, set `JEV_CHECKPOINT` to its absolute path and skip the download block.

```bash
JEV_CHECKPOINT=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny", revision="63057b786f90c0faf5a98ffaa285e05c9bb76a5d"))')
```

Check the checkpoint and its task compatibility before starting the optimizer.

```bash
export JEV_CHECKPOINT
args+=(--checkpoint "$JEV_CHECKPOINT")
python "$RECIPE/train.py" "${args[@]}" --validate-only
```

## Train, resume and export

CPU training (`--device cpu`) loads Tiny in float32 and updates the decision heads selected by the training manifest. On GPU, Tiny and Base keep their existing BF16 training modes. Keep the same device for every epoch of a run.

```bash
args+=(--device "${JEV_TRAIN_DEVICE:-cuda}")
python "$RECIPE/train.py" "${args[@]}" --trainable heads --output "$WORK/run" --epochs 1
python "$RECIPE/train.py" "${args[@]}" --trainable heads --output "$WORK/run" --epochs 2 --resume
python "$RECIPE/export.py" --run "$WORK/run" --weights model.pt.best --output "$WORK/export"
```

`--epochs 2 --resume` restores the model and optimizer from the last completed epoch and stops after epoch 2. Keep the run directory, original base weights, source and manifests together. Keep the original paths, data contents, seed, training mode and optimizer settings when resuming. A CPU run keeps the decision weights and optimizer in float32 in its native checkpoint. The full export and the compact export below both store trained heads at the original base precision (BF16 for official Tiny). Evaluate the exported weights to measure deployment performance.

| Path | How to use it |
| --- | --- |
| `$WORK/run/config.yaml` | Recover the base checkpoint, training configuration and manifest fingerprints. |
| `$WORK/run/model.pt` | Resume from the last completed epoch. |
| `$WORK/run/model.pt.best` | Export the checkpoint with the lowest validation loss. |
| `$WORK/export/` | Load this complete HF directory for inference. Export creates a new directory. |

## Export one lightweight decision head

For a run trained with `--trainable heads` and exactly one active task, export the two tensors and a JSON descriptor together. The same method supports Choice, Noul and Score. The commands below load the head from the run above and score the first validation recording. Write its request beside the manifest so its audio paths resolve correctly.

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

Distribute both files in `$WORK/compact` with the training question, ID, criteria order and original base revision. SDK 0.3.0 verifies the descriptor against the local HF base. The exporter reads the six base head tensors and checks both inactive layers against the saved checkpoint. Use the full export above for mixed tasks, adaptor or full-model training, or a base without an HF export receipt.

New single-task runs record the verified base receipt SHA-256 in `config.yaml`. Earlier runs require their original base files and `--base-receipt-sha256` from an independently recorded training revision. A missing training fingerprint or conflicting receipt stops the export. `--jev-source` can point to the SDK 0.3.0 checkout if the training source path is unavailable. Export publishes into a new directory only after both files pass SDK verification. An interrupted export can be retried at the same unused path.

## Calibrate after supervised training

Start from the exported supervised checkpoint. The `rlcd` objective uses the same labels and masks as SFT. Each question samples 32 decisions from one model forward, mixing in 5% uniform exploration. The example updates only the decision heads. Choose a learning rate and number of epochs on a separate validation set. [Training objective and label conventions](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/2379a53f6a5fdb6923d1a557ffa0df808fd963b3/finetune/README.md#calibrate-a-supervised-checkpoint)

```bash
rlcd=(--jev-source "$JEV_SOURCE" --checkpoint "$WORK/export" --objective rlcd
      --train "$WORK/data/train.jsonl" --validation "$WORK/data/validation.jsonl"
      --device "${JEV_TRAIN_DEVICE:-cuda}" --trainable heads --learning-rate 0.00005 --output "$WORK/rlcd")
python "$RECIPE/train.py" "${rlcd[@]}" --epochs 1
python "$RECIPE/train.py" "${rlcd[@]}" --epochs 2 --resume
python "$RECIPE/export.py" --run "$WORK/rlcd" --weights model.pt.best --output "$WORK/rlcd-export"
```

The training log reports a sampled policy-gradient loss that can be negative. Validation uses the exact Brier discrepancy, with an additional normalized ranked-probability term for Score. `model.pt.best` selects the lowest validation discrepancy. Keep the RLCD run directory to resume both the optimizer and the sampling sequence. To measure the effect, evaluate the SFT and RLCD exports on the same held-out recordings. Choice evaluation accepts `--choice-calibration` for Brier and expected calibration error alongside accuracy.

## Score the original and exported models

Use the same validation manifest for both checkpoints. The official benchmark writes predictions keyed by recording ID and a metrics report for each checkpoint. Use fresh filenames for a second run.

```bash
gpus=1; if [[ "${JEV_TRAIN_DEVICE:-cuda}" == cpu ]]; then gpus=0; fi
for tag in original tuned; do
  ckpt="$JEV_CHECKPOINT"
  if [[ "$tag" == tuned ]]; then ckpt="$WORK/export"; fi
  PYTHONPATH="$JEV_SOURCE/src" python "$JEV_SOURCE/benchmark/run.py" \
    --data "$WORK/data/validation.jsonl" --gpus "$gpus" --checkpoint "$ckpt" --output "$WORK/$tag.predictions.jsonl"
  PYTHONPATH="$JEV_SOURCE/src" python "$JEV_SOURCE/benchmark/evaluate.py" \
    --data "$WORK/data/validation.jsonl" --predictions "$WORK/$tag.predictions.jsonl" --output "$WORK/$tag.metrics.json"
done
```

For Score, compare `mae_normalized` and `rmse_normalized` in the two `.metrics.json` files. For Choice, read `records`, `accuracy` and `macro_f1` in the two `.metrics.json` files. In the generated tone example with the linked Tiny weights, both checkpoints classified the two clips correctly (accuracy and macro-F1 of 1.0). The per-clip probabilities changed after training. The tones check the training and export workflow. To measure performance on your task, use a separate test manifest with held-out speakers or recordings. [Label formats, training modes and task metrics](task-guide.md)

## If a step fails

| Symptom | What to check |
| --- | --- |
| `lacks the training helpers` | Check the revision in `JEV_SOURCE`. It must contain `src/qwen_audio_jev/training.py` and `data.py`. |
| Error identifying a manifest row, split or target | Open the reported row. Check the path against the manifest directory, the split name and the target against that request’s candidates or scale. |
| `Cannot resume with changed …` | Restore the original inputs and settings. For a changed dataset or learning rate, start a new run directory. |
| Base `all` exceeds device capacity | This recipe uses a single GPU. For the published Base weights, packed experts alone require at least 240 GiB with BF16 weights, gradients and AdamW state. Use `heads` or `adaptor` for partial fine-tuning, or use Tiny for a full-parameter run. |
