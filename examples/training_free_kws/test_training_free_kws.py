import subprocess
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from matcher import (
    SpeakerSubspaceProjector,
    TrainingFreeKWSMatcher,
    _linear_resample,
    arc_length_resample,
    calibrate_threshold,
    temporal_iou,
)


def test_arc_length_resample_speed_invariance() -> None:
    t = np.linspace(0.0, 1.0, 40)
    curve = np.stack([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)], axis=1)
    warped_t = t ** 1.8
    warped = np.stack([np.sin(2 * np.pi * warped_t), np.cos(2 * np.pi * warped_t)], axis=1)

    a = arc_length_resample(curve, 12)
    b = arc_length_resample(warped, 12)
    assert np.allclose(a, b, atol=0.06)


def test_speaker_projector_removes_speaker_shift() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(20, 12))
    spk_a = np.ones((1, 12)) * 3.0
    spk_b = np.ones((1, 12)) * -3.0
    proj = SpeakerSubspaceProjector.fit([base + spk_a, base + spk_b], ["A", "B"], rank=1)

    out_a = proj.transform(base + spk_a)
    out_b = proj.transform(base + spk_b)
    assert np.allclose(out_a, out_b, atol=1e-6)


def test_streaming_scan_nms_and_seconds_conversion() -> None:
    rng = np.random.default_rng(11)
    dim = 12
    kw = np.sin(np.linspace(0.0, 4.0, 20)[:, None] + np.arange(dim)[None, :] * 0.4)
    matcher = TrainingFreeKWSMatcher(output_length=8)
    matcher.enroll("wake_word", [kw])

    stream = 0.05 * rng.normal(size=(80, dim))
    stream[25:45] = kw
    hits = matcher.scan_stream(
        stream, window_length=20, threshold=0.75, iou_threshold=0.4, frame_hop_sec=0.06
    )
    assert len(hits) == 1
    assert hits[0].keyword == "wake_word"
    assert temporal_iou(hits[0].start_frame, hits[0].end_frame, 25, 45) > 0.6
    assert np.isclose(hits[0].start_sec, hits[0].start_frame * 0.06)
    assert np.isclose(hits[0].end_sec, hits[0].end_frame * 0.06)


def test_heldout_speaker_match_and_nonmatch_no_leakage() -> None:
    rng = np.random.default_rng(99)
    dim = 24
    t = np.linspace(0.0, 1.0, 20)[:, None]
    target = np.sin(2.0 * np.pi * t * np.linspace(1.0, 3.0, dim)[None, :])
    non_match = np.cos(2.0 * np.pi * t * np.linspace(1.5, 4.0, dim)[None, :])

    cal_spks = ("cal_0", "cal_1", "cal_2")
    speaker_basis, _ = np.linalg.qr(rng.normal(size=(dim, 2)))
    offsets = {
        s: (rng.normal(0.0, 2.5, size=(1, 2)) @ speaker_basis.T) + rng.normal(0.0, 0.15, size=(1, dim))
        for s in (*cal_spks, "heldout_eval")
    }

    cal_seqs, cal_ids = [], []
    for s in cal_spks:
        cal_seqs.extend([target + offsets[s], non_match + offsets[s]])
        cal_ids.extend([s, s])

    proj = SpeakerSubspaceProjector.fit(cal_seqs, cal_ids, rank=2)
    matcher = TrainingFreeKWSMatcher(output_length=8, projector=proj, resample="arc")
    matcher.enroll("target", [target + offsets["cal_0"]])

    pos_scores = [matcher.match_utterance(_linear_resample(target, 26) + offsets[s])[0][1] for s in cal_spks[1:]]
    neg_scores = [matcher.match_utterance(_linear_resample(non_match, 26) + offsets[s])[0][1] for s in cal_spks[1:]]
    thresh = calibrate_threshold(pos_scores, neg_scores)

    eval_match = np.zeros((70, dim)) + offsets["heldout_eval"]
    eval_match[20:48] = _linear_resample(target, 28) + offsets["heldout_eval"]
    eval_non = np.zeros((70, dim)) + offsets["heldout_eval"]
    eval_non[20:48] = _linear_resample(non_match, 28) + offsets["heldout_eval"]

    assert len(matcher.scan_stream(eval_match, window_length=24, threshold=thresh)) == 1
    assert len(matcher.scan_stream(eval_non, window_length=24, threshold=thresh)) == 0


def test_bundled_calibration_subspace_excludes_heldout_speakers() -> None:
    npz_path = THIS_DIR / "assets" / "cal_subspace_layer30.npz"
    proj, meta = SpeakerSubspaceProjector.load_npz(npz_path)
    cal_spks = {str(s) for s in meta["calibration_speakers"]}
    assert proj.n_speakers == len(cal_spks) == 83
    assert proj.basis.shape[0] == 512 and proj.basis.shape[1] >= 1
    assert "5911" not in cal_spks
    assert "6126" not in cal_spks
    assert 0.5 < float(meta["calibrated_threshold"]) < 1.0


def test_cli_rejects_partial_wav_and_conflicting_modes() -> None:
    demo_path = str(THIS_DIR / "demo.py")

    for bad_args in (
        ["--enroll_wav", "reference.wav"],
        ["--query_wav", "query.wav"],
        ["--synthetic", "--heldout-demo"],
        ["--heldout-demo", "--enroll_wav", "a.wav", "--query_wav", "b.wav"],
    ):
        res = subprocess.run(
            [sys.executable, demo_path, *bad_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 2, f"Expected exit 2 for {bad_args}, got {res.returncode}"
        assert "smoke_phrase" not in res.stdout
        assert "score=1.000" not in res.stdout

    default_res = subprocess.run(
        [sys.executable, demo_path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert default_res.returncode == 0
    assert "smoke_phrase" in default_res.stdout
