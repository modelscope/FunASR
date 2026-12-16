# Fine-tune and evaluate Jev on your own audio

[简体中文](task-guide_zh.md) · [Run the quickstart](README.md)

Suppose a customer support team wants to route callers, verify a returning speaker, rate call quality or detect speech during a call. Each task needs a question the model can answer from the supplied audio and a label with a precise meaning. The following examples use a streaming-trained Jev-Tiny checkpoint. Base supports the three offline examples.

## Prepare the manifests

Keep `train.jsonl`, `validation.jsonl` and your held-out test manifests in the same directory as `audio/`. The paths in each row are relative to its JSONL file. Split by caller, speaker or original session **before** extracting clips or constructing pairs. Keep both sides of a verification pair in the same split and keep all excerpts and augmentations from a call together. Use distinct IDs across splits. A new ID on the same recording still leaks audio between splits.

These four hypothetical training rows illustrate the business schema independently of the quickstart demo. Substitute your own permitted recordings and annotations. Validation and test rows use the same schema with `split` set to `validation` and `test`. The held-out test files below are named `test-intent.jsonl`, `test-speaker.jsonl`, `test-quality.jsonl` and `test-vad.jsonl`.

```jsonl
{"id":"intent-call034-turn2","task_id":"intent","split":"train","request":{"task":"choice","question":"What is the caller asking about in audio_0?","criteria":{"refund":"Return a payment","delivery":"Track a shipment","billing":"Explain a charge"},"audio":["audio/call034-turn2.wav"]},"target":"delivery","provenance":{"speaker_id":"caller-034"}}
{"id":"speaker-pair058","task_id":"speaker","split":"train","request":{"task":"noul","question":"Are audio_0 and audio_1 spoken by the same person?","audio_roles":["reference","comparison"],"audio":["audio/enroll058.wav","audio/call058.wav"]},"target":1,"provenance":{"speaker_id":"caller-058"}}
{"id":"quality-call062","task_id":"quality","split":"train","request":{"task":"score","question":"Rate the overall speech quality in audio_0.","criteria":["Bad","Poor","Fair","Good","Excellent"],"score_values":[1,2,3,4,5],"audio":["audio/call062.wav"]},"target":3.25,"provenance":{"speaker_id":"caller-062"}}
{"id":"vad-call071","task_id":"vad","split":"train","request":{"task":"noul","question":"Is speech active now?","streaming":true,"audio":["audio/call071.wav"]},"target":[-100,0,1,1],"supervision_mask":[0,1,1,1],"provenance":{"speaker_id":"caller-071"}}
```

- **Intent.** Use the exact candidate key as the target. Keep keys, definitions and display order consistent across train, validation, test and serving.
- **Speaker verification.** Here `1` means the same speaker. Include same-speaker and different-speaker pairs in validation and test. Training accepts probability labels in [0, 1]. The default binary evaluator requires a hard 0/1 label for each supervised test decision. For audio-only vote fractions, the [offline Noul scoring recipe](README.md#choose-a-training-target) passes `--noul-vote-baseline train.jsonl` to the Jev evaluator.
- **Call quality.** In the five-level example the listeners' average is MOS 4.25. Subtract 1 to obtain the native target 3.25. Its training weights are 0.75 at level 3 and 0.25 at level 4, with levels counted from zero.
- **Streaming VAD.** This example requires 10,240 samples, or 640 ms of 16 kHz mono audio. The four decisions end at 160, 320, 480 and 640 ms. Mask the first step if it has no reliable annotation. The remaining three steps contribute to training and evaluation. For a partial final step set `pad_final_chunk=true` and include its target and mask entry.

## Check for shared recordings and speakers

To evaluate new callers, give each person a stable pseudonymous ID across all files. Set `provenance.speaker_id` on every row. For a pair of different speakers, supply both IDs, for example `["caller-058","caller-104"]`. Use the same ID for two turns from one caller.

The training revision in the quickstart predates this optional check. With network access, download and unpack the [Jev source ZIP](https://codeload.github.com/QwenAudio/Qwen-Audio-Jev/zip/59e076811f4ae543ac0abeea0723515eae92af99) once. Set `JEV_CHECKER` to the absolute path of the unpacked directory containing `benchmark/` and `src/`. Leave `JEV_SOURCE` on the training revision. From the FunASR root, run the following in Bash with Python 3.10+ on CPU. All recordings stay local. No model is loaded.

```bash
DATA="$PWD/support-data"
TASK=speaker
python "$JEV_CHECKER/benchmark/check_splits.py" \
  --train "$DATA/train.jsonl" --validation "$DATA/validation.jsonl" \
  --test "$DATA/test-$TASK.jsonl" --group-key speaker_id
```

Change `TASK` to `intent`, `quality` or `vad` to check another labelled test file. Each run checks training and validation against each other and against that test file. Omit `--test "$DATA/test-$TASK.jsonl"` when there is no test file. Without `--group-key speaker_id`, the check covers IDs and audio only.

Exit 0 means the selected checks found no overlap. Exit 1 reports matches in `comparisons`. Check `affected_records` and `examples`. If a validation match shows `slot` 1 and a test match shows 0, the same recording appears in both positions. Keep that caller together when building your own splits. Exit 2 means an input needs attention, such as a missing speaker ID. [What the audio checks can detect](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/59e076811f4ae543ac0abeea0723515eae92af99/finetune/check-splits.md)

## Hold out speakers from one training pool

Use this route if you have training recordings and no validation split. Keep
official validation and test data out of the pool. Set `JEV_SOURCE` as in the
[quickstart](README.md#validate-the-data) and `JEV_CHECKER` as above. The
following CPU commands need no model. From the FunASR root, put four files
in `calls/` with one row per recording in each index.

| File | Example entry |
| --- | --- |
| `wav.scp` | `turn-17 audio/17.wav` (path relative to the index) |
| `targets` | `turn-17 refund` |
| `utt2spk` | `turn-17 caller-03` |
| `request.json` | `{"task":"choice","question":"What does the caller need?","criteria":["billing","refund"]}` |

Use matching recording IDs and one pseudonymous speaker ID per turn.
Rows can be in any order. For paired audio, pass two indexes to each flag,
for example `--wav-scp ref.scp query.scp --utt2spk ref.spk query.spk`.
Both speaker IDs are stored in attachment order in `provenance.speaker_id`.
Without `--utt2spk`, the importer omits speaker metadata.

Choose a target smaller than your pool in place of 140. Start with a fresh
`support-data/` path and no existing `calls/pool.jsonl`. Keep the audio files
in place after splitting.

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

For Parquet, put the training shards in `calls/` and install
[the Parquet reader](README.md#import-a-hugging-face-audio-dataset). Replace
only the `prepare_scp.py` command above with this invocation. Keep the
remaining split and check steps.

```bash
python "$RECIPE/prepare_parquet.py" --jev-source "$JEV_SOURCE" \
  --parquet "$POOL"/part-*.parquet --id-column id --target-column label \
  --speaker-column caller --request "$POOL/request.json" \
  --split train --output "$POOL/pool.jsonl"
```

Expect `NO_OVERLAP_DETECTED` and then `VALID`. Check the actual row counts
and label distribution. The splitter keeps related speakers and identical
audio together, even through intermediate pairs. The requested size can
change. If all rows are connected, add independent recordings. A speaker
can say different words, so this example does not require one label per
speaker. [Grouping and optional Choice stratification](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/59e076811f4ae543ac0abeea0723515eae92af99/finetune/check-splits.md#hold-out-whole-recordings)

For a concrete comparison, the [Speech Commands training subset](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/59e076811f4ae543ac0abeea0723515eae92af99/finetune/speech_commands.md#prepare-the-data)
has 704 speech clips from 538 speakers after excluding the 64 generated
silence examples. Shuffling just those clips in manifest order with Python
3.12's `random.Random(42).shuffle` and holding out the last 140 put 50
speakers on both sides. That affected 54 validation clips. Importing the
same pool through either format above gave the same 564 training and 140
validation clips, with 436 and 102 speakers and no shared speaker. This
compares split membership only. Keep the official evaluation files intact.

## Train and export

| `--trainable` | Parameters updated | When to use it |
| --- | --- | --- |
| `heads` | Decision heads used by the training data | Establish a baseline for new labels or questions. |
| `adaptor` | Those heads and the audio adaptor | Compare against the heads-only baseline when the target audio differs from the source domain. |
| `all` | The full model is trainable | Use Tiny for an initial full-parameter experiment. Check memory capacity before choosing Base. |

The default is one recording per optimizer step, AdamW at `--learning-rate 0.0001`, gradient norm clipping at 1 and `--seq-length 8192`. The supported sequence lengths are 2048, 4096 and 8192. Keep the validation data fixed when comparing modes.

Use the environment and public Jev revision in the [recipe README](README.md). From the FunASR repository root, set `JEV_SOURCE` and `JEV_CHECKPOINT` to the absolute paths of that checkout and the local pretrained checkpoint. This example trains the active decision heads and exports the epoch with the lowest validation loss.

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

With the training dependencies installed, `--check-inputs` decodes and packs both splits on CPU with the actual checkpoint tokenizer and frontend. It reports the longest packed input and the number of packed decisions in each split, including masked streaming windows. Use the same `--seq-length` for this check and training. Reference and comparison audio share one context, so two clips that fit individually can exceed the budget together. The lightweight `--validate-only` checks paths and labels before installation.

For paired Score, use `audio_roles=["reference","comparison"]`, put the clips in that order, and ask how the comparison differs from the reference. For example, with levels `["much quieter","similar","much louder"]`, a training target of `1.5` gives equal weight to the last two levels.

## Evaluate on held-out calls

Use the same labelled test manifest, question wording and candidate order for the pretrained and exported checkpoints. Each call to the official evaluator accepts a single head and a single streaming mode. Keeping separate manifests for applications also gives you interpretable task-specific results. The example below evaluates intent. Set `TASK` to `speaker`, `quality` or `vad` to evaluate the corresponding manifest. Use a fresh report directory for every run.

For Tiny evaluation on a CPU, use the [native CPU environment](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/dc8282335ed561a653f3aa175999f0297117f698/docs/environment.md#run-jev-tiny-on-cpu) and run this optional setup block before the scoring commands. It checks out the CPU benchmark in a separate directory while the training code stays at its original revision. For the default single-GPU evaluation, skip this block.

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

Check that `data_sha256`, `records` and `decisions` match in both metrics files. The evaluator matches predictions by ID and rejects missing, extra or duplicate IDs. For streaming, `decisions` counts all unmasked steps, so a longer recording can contribute more to the aggregate.

| Application | Read the held-out metrics |
| --- | --- |
| Intent | Compare accuracy and macro-F1. The evaluator reports macro-F1 when all rows share a candidate set. Inspect `gold_class_counts` for rare categories. |
| Speaker verification | Recall measures accepted genuine pairs. F1 balances precision and recall. ROC-AUC and EER require both gold classes. Choose a decision threshold on validation, then pass the fixed value to `evaluate.py` with `--threshold`. The default is 0.5. |
| Call quality | Compare `mae_normalized` and `rmse_normalized`, where native scores and targets are divided by K−1. On the fixed five-point MOS scale, normalized MAE 0.10 equals 0.40 MOS points. |
| Streaming VAD | Compare F1 and recall over the active mask positions. For silence-heavy calls, read those alongside accuracy to see whether actual speech is being detected. |

The prediction JSONL, its `.run.json` receipt and the metrics JSON let you trace the outcome to a checkpoint and manifest. For published dataset protocols and more task definitions, see the [official benchmark guide](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/d26fb1c0de7ab24f44f146932f8ce49e627ba843/benchmark/README.md) and [task catalog](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/d26fb1c0de7ab24f44f146932f8ce49e627ba843/examples/TASKS.md).
