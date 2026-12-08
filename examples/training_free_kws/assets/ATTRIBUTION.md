# Bundled Audio & Calibration Assets Attribution

All audio files in this directory are tiny excerpts derived from **LibriPhrase** (`E4rris/LibriPhrase_evalset`), which is segmented from **LibriSpeech** (`train-other-500`, OpenSLR SLR12) and distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

## Upstream Sources

- **LibriSpeech**: Panayotov et al., *ICASSP 2015* — https://www.openslr.org/12 (CC BY 4.0)
- **LibriPhrase Evalset**: Shin et al., *Interspeech 2021* — https://huggingface.co/datasets/E4rris/LibriPhrase_evalset (Code: https://github.com/gusrud1103/LibriPhrase)

## Included Files

| File | Role | Speaker ID | Transcript / Content | Size |
| :--- | :--- | :---: | :--- | ---: |
| `enroll_old_woman_spk1239.wav` | Enrollment reference (0.56 s) | `1239` | `"old woman"` | ~18 KB |
| `query_match_spk5911.wav` | Held-out positive query (1.27 s) | `5911` | `"little man old woman"` (gold `[0.65s, 1.27s]`) | ~40 KB |
| `query_nonmatch_spk6126.wav` | Held-out hard-negative query (1.86 s) | `6126` | `"that tenderness a studio"` | ~59 KB |
| `detected_old_woman_spk5911_0.72s_1.26s.wav` | Exported detection crop (`[0.72s, 1.26s)`) | `5911` | Cropped span from `query_match_spk5911.wav` | ~17 KB |
| `cal_subspace_layer30.npz` | Pre-fitted speaker subspace ($U_s$) & threshold (`0.8662`) | 83 calibration speakers | Strictly excludes held-out speakers `5911` and `6126` | ~25 KB |
