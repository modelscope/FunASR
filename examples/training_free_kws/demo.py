"""Training-free cross-speaker KWS demo for FunASR.

Three clearly separated modes:
  1. `--synthetic` (Plumbing / Smoke Test ONLY — zero downloads, NOT a cross-speaker claim):
       python examples/training_free_kws/demo.py --synthetic
  2. `--heldout-demo` (Real CC BY 4.0 Held-Out Speaker Match + Non-Match WAVs via SenseVoiceSmall):
       python examples/training_free_kws/demo.py --heldout-demo
  3. Custom audio WAVs (enroll 1+ takes, scan 1+ queries, optionally export detected WAV crops):
       python examples/training_free_kws/demo.py \\
         --enroll_wav kw.wav --query_wav test.wav --keyword "custom_cmd" \\
         --export_hits_dir ./hits
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from matcher import (
    KWSMatch,
    SpeakerSubspaceProjector,
    TrainingFreeKWSMatcher,
    _linear_resample,
)

ASSETS_DIR = THIS_DIR / "assets"


def _make_phrase_trajectory(seed: int, length: int = 24, dim: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, length)[:, None]
    freqs = rng.uniform(1.0, 3.5, size=(1, dim))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(1, dim))
    return np.sin(2.0 * np.pi * t * freqs + phases)


def _export_hit_wav(src_wav: Path, out_dir: Path, hit: KWSMatch, stem_prefix: str = "hit") -> Path:
    """Crop `[hit.start_sec, hit.end_sec)` from a 16-bit PCM WAV and save it to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_kw = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in hit.keyword)
    out_path = out_dir / f"{stem_prefix}_{safe_kw}_{hit.start_sec:.2f}s_{hit.end_sec:.2f}s.wav"
    with wave.open(str(src_wav), "rb") as rf:
        sr = rf.getframerate()
        nch = rf.getnchannels()
        sw = rf.getsampwidth()
        total = rf.getnframes()
        f0 = max(0, int(round(hit.start_sec * sr)))
        f1 = min(total, max(f0 + 1, int(round(hit.end_sec * sr))))
        rf.setpos(f0)
        raw = rf.readframes(f1 - f0)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        wf.writeframes(raw)
    return out_path


def run_synthetic_smoke_test() -> None:
    """Deterministic plumbing / smoke test ONLY (verifies shapes, NMS, and second conversion)."""
    print("=== [1] Deterministic Plumbing / Smoke Test (--synthetic) ===")
    print("NOTE: Zero-download plumbing check only; use --heldout-demo for real cross-speaker audio.\n")

    rng = np.random.default_rng(42)
    dim = 16
    hop_sec = 0.06  # Matches SenseVoiceSmall 10ms STFT hop * lfr_n=6
    ref = _make_phrase_trajectory(101, length=20, dim=dim)
    matcher = TrainingFreeKWSMatcher(output_length=8, resample="arc")
    matcher.enroll("smoke_phrase", [ref])

    query = 0.05 * rng.normal(size=(80, dim))
    query[28:48] = _linear_resample(ref, 20)
    hits = matcher.scan_stream(query, window_length=20, threshold=0.70, frame_hop_sec=hop_sec)
    print(f"Reference shape: {ref.shape} | Query shape: {query.shape} | frame_hop_sec={hop_sec}s")
    for h in hits:
        print(
            f"Hit '{h.keyword}' -> frames=[{h.start_frame}, {h.end_frame}), "
            f"time=[{h.start_sec:.2f}s, {h.end_sec:.2f}s), score={h.score:.3f}"
        )


def run_heldout_demo(args: argparse.Namespace) -> None:
    """Run the bundled CC BY 4.0 real-speech held-out speaker match & non-match example."""
    from funasr_extractor import SenseVoiceEncoderExtractor

    subspace_path = Path(args.subspace_npz) if args.subspace_npz else (ASSETS_DIR / "cal_subspace_layer30.npz")
    enroll_wav = ASSETS_DIR / "enroll_old_woman_spk1239.wav"
    match_wav = ASSETS_DIR / "query_match_spk5911.wav"
    nonmatch_wav = ASSETS_DIR / "query_nonmatch_spk6126.wav"

    projector, meta = SpeakerSubspaceProjector.load_npz(subspace_path)
    threshold = float(args.threshold) if args.threshold is not None else float(meta["calibrated_threshold"])
    cal_spks = [str(s) for s in meta.get("calibration_speakers", [])]

    print("=== [2] Real CC BY 4.0 Held-Out Speaker Demo (--heldout-demo) ===")
    print(
        f"Loaded leak-free subspace from {subspace_path.name}: "
        f"{projector.n_speakers} calibration speakers (5911/6126 excluded: "
        f"{'5911' not in cal_spks and '6126' not in cal_spks}), "
        f"calibrated_threshold={threshold:.4f}"
    )

    extractor = SenseVoiceEncoderExtractor(
        model_name=args.model, layer_index=args.layer, device=args.device
    )
    ref_traj, ref_meta = extractor.extract_wav(str(enroll_wav))
    pos_traj, pos_meta = extractor.extract_wav(str(match_wav))
    neg_traj, neg_meta = extractor.extract_wav(str(nonmatch_wav))

    print(
        f"Encoder: {ref_meta.model_name} | Layer: {ref_meta.layer} | "
        f"frame_hop_sec={ref_meta.frame_hop_sec}s"
    )
    print(
        f"Shapes -> Reference: {ref_meta.shape} | Match query: {pos_meta.shape} | "
        f"Non-match query: {neg_meta.shape}\n"
    )

    matcher = TrainingFreeKWSMatcher(output_length=8, projector=projector, resample="arc")
    matcher.enroll("old woman", [ref_traj])
    win_len = max(6, ref_traj.shape[0])

    pos_hits = matcher.scan_stream(
        pos_traj, window_length=win_len, threshold=threshold, hop=1, frame_hop_sec=pos_meta.frame_hop_sec
    )
    neg_hits = matcher.scan_stream(
        neg_traj, window_length=win_len, threshold=threshold, hop=1, frame_hop_sec=neg_meta.frame_hop_sec
    )
    all_neg = matcher.scan_stream(
        neg_traj, window_length=win_len, threshold=0.0, hop=1, frame_hop_sec=neg_meta.frame_hop_sec
    )
    neg_peak = max((h.score for h in all_neg), default=0.0)

    print(f"Positive query ({match_wav.name}, spk=5911, gold=[0.65s, 1.27s]) -> {len(pos_hits)} hit(s):")
    for h in pos_hits:
        print(
            f"  [ACCEPT] '{h.keyword}' frames=[{h.start_frame}, {h.end_frame}) "
            f"time=[{h.start_sec:.2f}s, {h.end_sec:.2f}s) score={h.score:.4f} >= {threshold:.4f}"
        )
        if args.export_hits_dir:
            saved = _export_hit_wav(match_wav, Path(args.export_hits_dir), h, stem_prefix="heldout_match")
            print(f"    -> Exported cropped WAV: {saved}")

    print(f"Hard-negative query ({nonmatch_wav.name}, spk=6126) -> {len(neg_hits)} hit(s):")
    if not neg_hits:
        print(f"  [REJECT] No false triggers (peak_score={neg_peak:.4f} < {threshold:.4f})")


def run_custom_wav_demo(args: argparse.Namespace) -> None:
    """User-friendly WAV inference: enroll 1+ clips, scan 1+ queries, optionally export hit WAVs."""
    from funasr_extractor import SenseVoiceEncoderExtractor

    projector = None
    threshold = args.threshold
    if args.subspace_npz:
        projector, meta = SpeakerSubspaceProjector.load_npz(args.subspace_npz)
        if threshold is None and "calibrated_threshold" in meta:
            threshold = float(meta["calibrated_threshold"])
    if threshold is None:
        threshold = 0.85

    extractor = SenseVoiceEncoderExtractor(
        model_name=args.model, layer_index=args.layer, device=args.device
    )
    enroll_trajs = []
    for wav in args.enroll_wav:
        traj, meta = extractor.extract_wav(wav)
        enroll_trajs.append(traj)
        print(f"Enrolled '{args.keyword}' from {wav} -> shape={meta.shape}, hop={meta.frame_hop_sec}s")

    matcher = TrainingFreeKWSMatcher(output_length=8, projector=projector, resample="arc")
    matcher.enroll(args.keyword, enroll_trajs)
    win_len = max(6, int(np.median([t.shape[0] for t in enroll_trajs])))

    for q_wav in args.query_wav:
        q_traj, q_meta = extractor.extract_wav(q_wav)
        hits = matcher.scan_stream(
            q_traj,
            window_length=win_len,
            threshold=threshold,
            hop=1,
            frame_hop_sec=q_meta.frame_hop_sec,
        )
        print(f"\nQuery {q_wav} (shape={q_meta.shape}, threshold={threshold:.4f}) -> {len(hits)} hit(s):")
        if not hits:
            print("  No matches above threshold.")
            continue
        for idx, h in enumerate(hits):
            print(
                f"  [{idx}] '{h.keyword}' frames=[{h.start_frame}, {h.end_frame}), "
                f"time=[{h.start_sec:.2f}s, {h.end_sec:.2f}s), score={h.score:.4f}"
            )
            if args.export_hits_dir:
                saved = _export_hit_wav(
                    Path(q_wav), Path(args.export_hits_dir), h, stem_prefix=Path(q_wav).stem
                )
                print(f"      -> Exported cropped WAV: {saved}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Training-free cross-speaker KWS demo for FunASR.")
    parser.add_argument("--synthetic", action="store_true", help="Zero-download deterministic plumbing smoke test")
    parser.add_argument("--heldout-demo", action="store_true", help="Run bundled CC BY 4.0 held-out speaker WAV demo")
    parser.add_argument("--model", default="iic/SenseVoiceSmall", help="FunASR model ID (default: iic/SenseVoiceSmall)")
    parser.add_argument("--layer", type=int, default=30, help="Encoder block index (default: 30; -1 = final encoder_out)")
    parser.add_argument("--device", default="cpu", help="Inference device for FunASR encoder (e.g. cpu or cuda:0)")
    parser.add_argument("--enroll_wav", nargs="+", help="1+ enrollment WAV paths for the target keyword")
    parser.add_argument("--query_wav", nargs="+", help="1+ query WAV paths to scan")
    parser.add_argument("--keyword", default="custom_keyword", help="Target keyword label")
    parser.add_argument("--subspace_npz", help="Optional pre-fitted SpeakerSubspaceProjector .npz path")
    parser.add_argument("--threshold", type=float, default=None, help="Detection cosine threshold")
    parser.add_argument("--export_hits_dir", help="Optional directory to save cropped WAVs for detected spans")
    args = parser.parse_args(argv)

    has_enroll = bool(args.enroll_wav)
    has_query = bool(args.query_wav)
    if has_enroll != has_query:
        parser.error("--enroll_wav and --query_wav must both be provided for custom WAV inference.")

    has_custom = has_enroll and has_query
    active_modes = [
        name
        for name, enabled in (
            ("--synthetic", args.synthetic),
            ("--heldout-demo", args.heldout_demo),
            ("--enroll_wav/--query_wav", has_custom),
        )
        if enabled
    ]
    if len(active_modes) > 1:
        parser.error(f"Conflicting demo modes specified: {', '.join(active_modes)}. Choose only one.")

    if not args.heldout_demo and not has_custom:
        if args.subspace_npz or args.export_hits_dir:
            parser.error("--subspace_npz and --export_hits_dir require --heldout-demo or --enroll_wav/--query_wav.")
        run_synthetic_smoke_test()
        return 0

    if has_custom:
        run_custom_wav_demo(args)
        return 0
    run_heldout_demo(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
