# Fine-tune Qwen-Audio-Jev with FunASR

This single-GPU recipe trains Jev's decision heads, or the heads together with additional model parameters. It uses the FunASR training loop, including validation, checkpoint selection and epoch-level resume. Start with Jev-Tiny and `--trainable heads`.

## Environment

Use Bash on Linux with FFmpeg, one BF16-capable NVIDIA GPU and matching CUDA builds of PyTorch and torchaudio. From a FunASR checkout containing this recipe, clone the tested Jev source into a new sibling directory and point `JEV_CHECKPOINT` at your local HF weights.

```bash
git clone https://github.com/QwenAudio/Qwen-Audio-Jev.git ../Qwen-Audio-Jev
export JEV_SOURCE="$(cd ../Qwen-Audio-Jev && pwd)"
git -C "$JEV_SOURCE" switch --detach f6c15a87550d44c0541837aaf7437f1c14ce3ded
export JEV_CHECKPOINT=/path/to/local/Jev-Tiny-HF-checkpoint
export CUDA_VISIBLE_DEVICES=0
export RECIPE=examples/qwen_audio_jev/finetune
python -m pip install -e '.[train]' -r "$JEV_SOURCE/requirements/hf.txt" openai-whisper
```

FunASR runs each training and validation step. The Jev checkout supplies the HF processor and model, labelled-manifest reader, decision states and supervised loss. Use the tokenizer, frontend assets and safetensors from the same checkpoint revision. [Jev training and data reference](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/f6c15a87550d44c0541837aaf7437f1c14ce3ded/finetune/README.md)

## Prepare labelled data

Create separate `train.jsonl` and `validation.jsonl` manifests with `split` set to `train` and `validation` respectively. Keep each speaker or original recording in one split, and give each example a unique ID. Audio paths resolve relative to the manifest. Example training record:

```json
{"id":"intent-001","split":"train","request":{"task":"choice","question":"Which intent is expressed in audio_0?","criteria":{"balance":null,"pay_bill":null},"audio":["audio/001.wav"]},"target":"pay_bill"}
```

| Head | Target |
| --- | --- |
| `choice` | Exact key from the ordered candidates in `request.criteria`. |
| `noul` | Probability in [0, 1] that the question's proposition is true. For paired audio, preserve the order of the two clips. |
| `score` | Native value from 0 to K−1 for K ordered levels. Fractional values supervise the adjacent levels. A five-level MOS of 4.25 uses `target=3.25`. |

For a streaming-trained Tiny checkpoint, set `"streaming":true` in the request and supply one target per 2,560 samples of 16 kHz mono audio (160 ms). An optional `supervision_mask` list uses 1 for supervised steps and 0 for warm-up or undefined steps. To include a partial final step, set `pad_final_chunk` to true and include its target. The full-size model supports offline requests.

## Train, resume and export

For a self-contained workflow check, generate four one-second tones. The training and validation sets each contain one low tone and one high tone at different frequencies. For your own task, point the same commands at your labelled manifests.

```bash
python "$RECIPE/make_smoke_data.py" ./tone-data
args=(--jev-source "$JEV_SOURCE" --checkpoint "$JEV_CHECKPOINT" --train tone-data/train.jsonl --validation tone-data/validation.jsonl)
python "$RECIPE/train.py" "${args[@]}" --validate-only
python "$RECIPE/train.py" "${args[@]}" --output runs/jev --trainable heads --epochs 1

# Restore model and optimizer from the last completed epoch and train to epoch 2.
python "$RECIPE/train.py" "${args[@]}" --output runs/jev --trainable heads --epochs 2 --resume

# Export the checkpoint with the lowest validation loss as a complete HF directory.
python "$RECIPE/export.py" --run runs/jev --weights model.pt.best --output exports/jev-best
```

`heads` trains the task heads used by the training set. `adaptor` also trains the audio adaptor. `all` trains the full model and requires enough memory for optimizer state and gradients. For full-parameter training of the Base checkpoint, the recipe checks a lower bound for the memory required by the packed MoE experts. The audio model, other parameters and activations need additional memory.

The recipe runs one recording per step with AdamW, a fixed learning rate of 1e-4 and gradient norm clipping at 1. It validates and saves after each epoch. Keep the original HF checkpoint and Jev runtime available to resume training or merge a partial checkpoint. Use the exported HF directory as the checkpoint for subsequent inference.
