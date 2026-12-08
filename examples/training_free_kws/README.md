# Training-Free Cross-Speaker KWS Example

A lightweight, pure-NumPy example showing how to perform **1-shot, training-free, cross-speaker keyword spotting (KWS)** on frozen frame-level speech representations (`[T, D]`) from a named FunASR encoder, without modifying core `funasr` modules or retraining `FSMN-KWS` / `SANM-KWS` checkpoints.

## Quick Start

1. **Zero-download plumbing smoke test** (verifies shapes, Temporal IoU NMS, and frame-to-second conversion — *not a cross-speaker accuracy claim*):
   ```bash
   python examples/training_free_kws/demo.py --synthetic
   ```

2. **Real-speech held-out speaker demo** (uses the bundled CC BY 4.0 WAV clips + leak-free calibration subspace; downloads `iic/SenseVoiceSmall` on first run):
   ```bash
   python examples/training_free_kws/demo.py --heldout-demo --export_hits_dir /tmp/kws_hits
   ```
   *(Pass `--device cuda:0` if a GPU is available.)*

3. **Run on your own WAV files** (enroll 1+ takes, scan 1+ queries, and export detected spans as WAV clips):
   ```bash
   python examples/training_free_kws/demo.py \
     --model iic/SenseVoiceSmall --layer 30 \
     --subspace_npz examples/training_free_kws/assets/cal_subspace_layer30.npz \
     --enroll_wav path/to/enroll.wav \
     --query_wav path/to/query1.wav path/to/query2.wav \
     --keyword "my_wake_word" \
     --export_hits_dir ./detected_hits
   ```

4. **Run unit tests** (works from the FunASR repo root):
   ```bash
   pytest examples/training_free_kws/test_training_free_kws.py -v
   ```

---

## Concrete Path: Audio WAV → FunASR Encoder → `[T, D]` → Seconds

Encoder inference is isolated in [`funasr_extractor.py`](funasr_extractor.py) (lazy-imported only when running on WAVs), while [`matcher.py`](matcher.py) depends only on `numpy`:

- **Named Model & Layer**: `iic/SenseVoiceSmall` (`SenseVoiceEncoderSmall`, with `encoders0` + 49 `encoders` blocks). Use `--layer 30` (`model.encoder.encoders[30]`, recommended for fine temporal localization & low false alarms) or `--layer -1` (final `encoder_out`).
- **4-Token Prompt Prefix Slicing**: `SenseVoiceSmall` prepends 4 query embeddings (`language`, `event`, `emo`, `textnorm`) before `model.encoder(...)`, so audio frame `0` starts at index `4` (`hidden[0, 4:valid_len, :]`).
- **Frame Hop**: `WavFrontend` uses a `10 ms` STFT shift with `lfr_n = 6`, giving **`frame_hop_sec = 0.06` s (60 ms per frame)**.
- **Reference & Query Shapes** (`D = 512`):
  - Enrollment reference (`assets/enroll_old_woman_spk1239.wav`, `0.56 s`): `[T_ref, D] = (9, 512)`
  - Positive query (`assets/query_match_spk5911.wav`, `1.27 s`): `[T_query, D] = (21, 512)`
  - Hard-negative query (`assets/query_nonmatch_spk6126.wav`, `1.86 s`): `[T_neg, D] = (31, 512)`
- **Interpreting Returned Start/End Times**: `scan_stream(...)` returns `KWSMatch(keyword, score, start_frame, end_frame, start_sec, end_sec)` where `start_sec = start_frame * frame_hop_sec` and `end_sec = end_frame * frame_hop_sec`. For example, `frames=[12, 21)` at `0.06 s/frame` maps to **`[0.72s, 1.26s)`** vs. gold `[0.65s, 1.27s]`: in continuous time (e.g., `temporal_iou(720, 1260, 650, 1270)` in ms), intersection `0.54 s` / union `0.62 s` gives **IoU = `0.871`** (if gold is first quantized to 60 ms frames `[11, 21)`, frame IoU is `9/10 = 0.900`).

---

## Bundled Audio Samples (Input & Exported Detection WAVs)

All audio clips below are tiny excerpts from **LibriPhrase** / **LibriSpeech** (CC BY 4.0; see [`assets/ATTRIBUTION.md`](assets/ATTRIBUTION.md)) so you can listen directly to both the inputs and the cropped detection output:

| Role | Speaker | Transcript / Span | Audio File (Click to Download / Listen) | Outcome (`iic/SenseVoiceSmall`, Layer 30) |
| :--- | :---: | :--- | :--- | :--- |
| **Enrollment Input** | `1239` | `"old woman"` (`0.56 s`, `(9, 512)`) | [`assets/enroll_old_woman_spk1239.wav`](assets/enroll_old_woman_spk1239.wav) | 1-shot reference template |
| **Positive Query Input** | `5911` (held-out) | `"little man old woman"` (`1.27 s`, `(21, 512)`) | [`assets/query_match_spk5911.wav`](assets/query_match_spk5911.wav) | **[ACCEPT]** `score=0.8807 >= 0.8662` |
| **Exported Detection Crop** | `5911` (held-out) | Detected `[0.72s, 1.26s)` (gold `[0.65s, 1.27s]`) | [`assets/detected_old_woman_spk5911_0.72s_1.26s.wav`](assets/detected_old_woman_spk5911_0.72s_1.26s.wav) | Continuous IoU = `0.871` (`0.54s / 0.62s`) |
| **Hard-Negative Input** | `6126` (held-out) | `"that tenderness a studio"` (`1.86 s`, `(31, 512)`) | [`assets/query_nonmatch_spk6126.wav`](assets/query_nonmatch_spk6126.wav) | **[REJECT]** `peak=0.7911 < 0.8662` |

### How the Speaker Subspace & Threshold Were Obtained (Zero Evaluation Leakage)

Both the orthogonal speaker subspace ($I - U_s U_s^T$) and the detection threshold (`0.8662`) stored in [`assets/cal_subspace_layer30.npz`](assets/cal_subspace_layer30.npz) were obtained **strictly from 83 calibration speakers** in LibriPhrase without touching held-out speakers `5911` and `6126`:
1. `SpeakerSubspaceProjector.fit(...)` estimated the rank-6 speaker subspace $U_s$ solely from calibration speaker trajectories (`"5911"` and `"6126"` excluded; verified in `test_training_free_kws.py`).
2. `calibrate_threshold(cal_pos_scores, cal_neg_scores)` selected **`0.8662`** under a **40-keyword multi-template open-set calibration scan** over the calibration split (where each negative score is the maximum response across all 40 enrolled keyword templates, yielding a slightly more conservative threshold than the single-keyword `0.841` threshold reported below).

---

## Externally Reported Results & Public Datasets

The multi-speaker benchmark numbers below are **externally reported offline evaluations** on public datasets (not reproduced by this PR's lightweight unit tests; dataset-wide Mean IoU is computed on quantized 60 ms frames against ground-truth spans):

| Public Dataset | URL & License | Encoder Layer | Method | AUROC | Single-KW Thresh | Held-Out TPR | Hard-Neg FPR | Mean IoU |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **LibriPhrase Evalset** (English) | [E4rris/LibriPhrase_evalset](https://huggingface.co/datasets/E4rris/LibriPhrase_evalset) / [LibriSpeech SLR12](https://www.openslr.org/12) (CC BY 4.0) | `encoder.encoders[30]` | Raw (`linear`) | 0.980 | 0.814 | 98.1% | 25.0% | 0.895 |
| **LibriPhrase Evalset** (English) | [E4rris/LibriPhrase_evalset](https://huggingface.co/datasets/E4rris/LibriPhrase_evalset) / [LibriSpeech SLR12](https://www.openslr.org/12) (CC BY 4.0) | `encoder.encoders[30]` | **Disentangled (`arc` + $I - U_s U_s^T$)** | **0.977** | **0.841** | **94.2%** | **1.9%** | **0.900** |
| **Shanghai Dialect Corpus** (2-char Wu phrases) | [TingChen-ppmc/Shanghai_Dialect_Conversational_Speech_Corpus](https://huggingface.co/datasets/TingChen-ppmc/Shanghai_Dialect_Conversational_Speech_Corpus) | `encoder_out (-1)` | Raw (`linear`) | 0.927 | 0.716 | 84.0% | 24.0% | 0.661 |
| **Shanghai Dialect Corpus** (2-char Wu phrases) | [TingChen-ppmc/Shanghai_Dialect_Conversational_Speech_Corpus](https://huggingface.co/datasets/TingChen-ppmc/Shanghai_Dialect_Conversational_Speech_Corpus) | `encoder_out (-1)` | **Disentangled (`arc` + $I - U_s U_s^T$)** | **0.951** | **0.745** | **94.0%** | **12.0%** | **0.632** |

*Note on threshold difference:* Each row in the table above tunes a **Single-KW Thresh** (`0.841` for LibriPhrase) on a single-keyword-per-trial calibration scan, whereas [`assets/cal_subspace_layer30.npz`](assets/cal_subspace_layer30.npz) stores `0.8662` calibrated against all 40 LibriPhrase keywords simultaneously.

## Reference

Adapted from [disentangle-acoustic-print](https://github.com/leeoisaboy/disentangle-acoustic-print).
