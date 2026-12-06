# Fine-tune Qwen-Audio-Jev with FunASR

[简体中文](README_zh.md) · [Train and evaluate on your own data](task-guide.md)

Train Jev-Tiny to answer “Is this a low or high tone?” FunASR runs the optimizer, validation and checkpointing. Jev supplies the audio processor, decision heads and supervised loss. This single-GPU walkthrough takes four generated WAV files through training, resume, HF export and scoring.

## Set up the two repositories and weights

Use Bash from the root of a FunASR checkout containing this recipe. Start in a Linux Python environment with FFmpeg and matching CUDA builds of PyTorch and torchaudio. Select one BF16-capable GPU. Replace `JEV_CHECKPOINT` with a complete local HF snapshot containing weights, tokenizer and frontend assets. If you already have a Jev source checkout, set `JEV_SOURCE` to that path and select the revision below. [Published Tiny checkpoint](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/63057b786f90c0faf5a98ffaa285e05c9bb76a5d)

```bash
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git ../Qwen-Audio-Jev
export JEV_SOURCE="$(cd ../Qwen-Audio-Jev && pwd)"
git -C "$JEV_SOURCE" switch --detach d26fb1c0de7ab24f44f146932f8ce49e627ba843
export JEV_CHECKPOINT=/absolute/path/to/Jev-Tiny-HF
export RECIPE="$PWD/examples/qwen_audio_jev/finetune"
export CUDA_VISIBLE_DEVICES=0
python -m pip install -e '.[train]' -r "$JEV_SOURCE/requirements/hf.txt" openai-whisper
```

## Validate the data

Run the following blocks in the same shell. The generator creates one low and one high tone in each split, with different frequencies across splits. The trainer reads audio paths relative to each manifest. The check should print `{"status": "VALID", "active_heads": ["choice"]}`. For a CPU-only manifest check you can omit `--checkpoint`. Supplying it also checks the model variant against the requests.

```bash
mkdir -p runs
export WORK="$(mktemp -d "$PWD/runs/jev.XXXXXXXX")"
python "$RECIPE/make_smoke_data.py" "$WORK/data"
args=(--jev-source "$JEV_SOURCE" --checkpoint "$JEV_CHECKPOINT"
      --train "$WORK/data/train.jsonl" --validation "$WORK/data/validation.jsonl")
python "$RECIPE/train.py" "${args[@]}" --validate-only
```

## Train, resume and export

```bash
python "$RECIPE/train.py" "${args[@]}" --trainable heads --output "$WORK/run" --epochs 1
python "$RECIPE/train.py" "${args[@]}" --trainable heads --output "$WORK/run" --epochs 2 --resume
python "$RECIPE/export.py" --run "$WORK/run" --weights model.pt.best --output "$WORK/export"
```

`--epochs 2 --resume` restores the model and optimizer from the last completed epoch and stops after epoch 2. Keep the run directory, original base weights, source and manifests together. Keep the original paths, data contents, seed, training mode and optimizer settings when resuming.

| Path | How to use it |
| --- | --- |
| `$WORK/run/config.yaml` | Recover the base checkpoint, training configuration and manifest fingerprints. |
| `$WORK/run/model.pt` | Resume from the last completed epoch. |
| `$WORK/run/model.pt.best` | Export the checkpoint with the lowest validation loss. |
| `$WORK/export/` | Load this complete HF directory for inference. Export creates a new directory. |

## Score the original and exported models

Use the same two validation clips and question for both checkpoints. The official benchmark writes predictions keyed by recording ID and a metrics report for each checkpoint. Use fresh filenames for a second run.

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

Read `records`, `accuracy` and `macro_f1` in the two `.metrics.json` files. In a run with the linked Tiny weights, both checkpoints classified the two clips correctly (accuracy and macro-F1 of 1.0). The per-clip probabilities changed after training. The tones check the training and export workflow. To measure performance on your task, use a separate test manifest with held-out speakers or recordings. [Label formats, training modes and task metrics](task-guide.md)

## If a step fails

| Symptom | What to check |
| --- | --- |
| `lacks the training helpers` | Check the revision in `JEV_SOURCE`. It must contain `src/qwen_audio_jev/training.py` and `data.py`. |
| Error identifying a manifest row, split or target | Open the reported row. Check the path against the manifest directory, the split name and the target against that request’s candidates or scale. |
| `Cannot resume with changed …` | Restore the original inputs and settings. For a changed dataset or learning rate, start a new run directory. |
| Base `all` exceeds device capacity | This recipe uses a single GPU. For the published Base weights, packed experts alone require at least 240 GiB with BF16 weights, gradients and AdamW state. Use `heads` or `adaptor` for partial fine-tuning, or use Tiny for a full-parameter run. |
