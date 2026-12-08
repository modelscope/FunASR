"""Training-free cross-speaker keyword spotting (KWS) on frozen frame-level features.

Pure NumPy implementation designed to pair with any frozen FunASR speech encoder
(e.g., SenseVoiceSmall, Paraformer, or custom SSL/Fbank frontends):
  1. Orthogonal speaker subspace projection (I - U_s U_s^T) to strip speaker timbre.
  2. Arc-length resampling for deterministic, O(T) speed-invariant temporal alignment.
  3. 4-view acoustic fingerprint (static, delta, speed, acceleration).
  4. Multi-scale sliding-window online matching with Temporal IoU NMS and second-level timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

EPSILON = 1e-12


def l2_normalize(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return L2-normalized values along the given axis."""
    array = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(array, axis=axis, keepdims=True)
    return array / np.maximum(norm, EPSILON)


def _linear_resample(values: np.ndarray, output_length: int) -> np.ndarray:
    """Resample an array along axis 0 to `output_length` via linear interpolation."""
    frames = len(values)
    if frames == output_length:
        return values.copy()
    positions = np.linspace(0.0, frames - 1.0, output_length)
    lower = np.floor(positions).astype(int)
    upper = np.minimum(lower + 1, frames - 1)
    weight = (positions - lower).reshape((-1,) + (1,) * (values.ndim - 1))
    return values[lower] * (1.0 - weight) + values[upper] * weight


def arc_length_resample(frames: np.ndarray, output_length: int) -> np.ndarray:
    """Resample a [T, D] trajectory at equal increments of cumulative chord length.

    Invariant to monotonic speaking-rate warps while remaining deterministic and O(T).
    """
    array = np.asarray(frames, dtype=np.float64)
    if array.ndim != 2 or len(array) < 2:
        raise ValueError("frames must have shape [time >= 2, dimension]")
    if output_length < 2:
        raise ValueError("output_length must be at least 2")
    steps = np.linalg.norm(np.diff(array, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(steps)))
    total = float(cumulative[-1])
    if total <= EPSILON:
        return _linear_resample(array, output_length)
    targets = np.linspace(0.0, total, output_length)
    positions = np.interp(targets, cumulative, np.arange(len(array), dtype=np.float64))
    lower = np.floor(positions).astype(int)
    upper = np.minimum(lower + 1, len(array) - 1)
    weight = (positions - lower).reshape(-1, 1)
    return array[lower] * (1.0 - weight) + array[upper] * weight


@dataclass(frozen=True)
class SpeakerSubspaceProjector:
    """Remove a low-rank speaker subspace estimated from speaker centroids (I - U_s U_s^T)."""

    mean: np.ndarray
    basis: np.ndarray
    explained_variance_ratio: np.ndarray
    n_speakers: int

    @classmethod
    def fit(
        cls,
        sequences: Sequence[np.ndarray],
        speaker_ids: Sequence[str],
        rank: int | None = None,
        variance_threshold: float = 0.95,
    ) -> "SpeakerSubspaceProjector":
        if len(sequences) != len(speaker_ids) or not sequences:
            raise ValueError("sequences and speaker_ids must be non-empty and equal length")
        speakers = np.asarray(speaker_ids)
        speaker_means = []
        for spk in np.unique(speakers):
            frames = np.concatenate(
                [np.asarray(seq, dtype=np.float64) for seq, s in zip(sequences, speakers) if s == spk],
                axis=0,
            )
            speaker_means.append(frames.mean(axis=0))
        matrix = np.stack(speaker_means)
        if matrix.shape[0] < 2:
            raise ValueError("speaker subspace estimation needs at least two speakers")
        mean = matrix.mean(axis=0)
        centered = matrix - mean
        cov = centered.T @ centered / float(len(centered) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        total = float(eigvals.sum())
        if total <= EPSILON:
            selected, ratios = 0, np.zeros(0, dtype=np.float64)
        else:
            ratios = eigvals / total
            if rank is None:
                selected = int(np.searchsorted(np.cumsum(ratios), variance_threshold) + 1)
            else:
                selected = int(rank)
            selected = max(0, min(selected, len(eigvals), len(centered) - 1))
        return cls(
            mean=mean,
            basis=np.ascontiguousarray(eigvecs[:, :selected]),
            explained_variance_ratio=ratios[:selected],
            n_speakers=len(speaker_means),
        )

    def transform(self, frames: np.ndarray) -> np.ndarray:
        array = np.asarray(frames, dtype=np.float64)
        if not self.basis.size:
            return array.copy()
        centered = array - self.mean
        projected = centered - (centered @ self.basis) @ self.basis.T
        return projected + self.mean

    def save_npz(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        """Save the fitted speaker subspace (and optional calibration metadata) to a `.npz` file."""
        payload: dict[str, Any] = {
            "mean": self.mean,
            "basis": self.basis,
            "explained_variance_ratio": self.explained_variance_ratio,
            "n_speakers": np.int64(self.n_speakers),
        }
        if extra_meta:
            payload.update(extra_meta)
        np.savez(path, **payload)

    @classmethod
    def load_npz(cls, path: str | Path) -> tuple["SpeakerSubspaceProjector", dict[str, Any]]:
        """Load a fitted `SpeakerSubspaceProjector` and any stored metadata from `.npz`."""
        with np.load(path, allow_pickle=False) as data:
            projector = cls(
                mean=np.asarray(data["mean"], dtype=np.float64),
                basis=np.asarray(data["basis"], dtype=np.float64),
                explained_variance_ratio=np.asarray(data["explained_variance_ratio"], dtype=np.float64),
                n_speakers=int(data["n_speakers"]),
            )
            meta: dict[str, Any] = {}
            for key in data.files:
                if key in ("mean", "basis", "explained_variance_ratio", "n_speakers"):
                    continue
                val = data[key]
                meta[key] = val.item() if val.ndim == 0 else val
        return projector, meta


def acoustic_fingerprint(
    frames: np.ndarray,
    output_length: int = 8,
    resample: str = "arc",
) -> np.ndarray:
    """Build a unit-norm 4-view acoustic fingerprint (static, delta, speed, acceleration)."""
    traj = np.asarray(frames, dtype=np.float64)
    if traj.ndim != 2 or len(traj) < 2:
        raise ValueError("frames must have shape [time >= 2, dimension]")
    static = l2_normalize(traj.mean(axis=0))
    raw_delta = np.diff(traj, axis=0)
    speed_curve = np.linalg.norm(raw_delta, axis=1)
    accel_curve = np.linalg.norm(np.diff(raw_delta, axis=0), axis=1) if len(raw_delta) >= 2 else np.zeros(2)

    if resample == "arc":
        sampled = arc_length_resample(traj, output_length + 1)
        delta = np.diff(sampled, axis=0).reshape(-1)
    elif resample == "linear":
        delta = _linear_resample(raw_delta, output_length).reshape(-1)
    else:
        raise ValueError("resample must be 'arc' or 'linear'")

    delta = l2_normalize(delta)
    speed = l2_normalize(_linear_resample(speed_curve.reshape(-1, 1), output_length).reshape(-1))
    accel = l2_normalize(_linear_resample(accel_curve.reshape(-1, 1), max(output_length - 1, 2)).reshape(-1))
    w = np.sqrt(np.asarray([0.45, 0.20, 0.20, 0.15], dtype=np.float64))
    return l2_normalize(np.concatenate((w[0] * static, w[1] * delta, w[2] * speed, w[3] * accel)))


def temporal_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Intersection-over-union for two half-open frame intervals [start, end)."""
    overlap = max(0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return float(overlap / union) if union > 0 else 0.0


def calibrate_threshold(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Compute a leak-free threshold strictly from calibration positive/negative scores.

    Uses the midpoint between the calibration minimum positive score and maximum negative score
    when separable; otherwise picks the F1-maximizing sweep threshold over calibration scores.
    """
    pos = np.asarray(list(pos_scores), dtype=np.float64)
    neg = np.asarray(list(neg_scores), dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("pos_scores and neg_scores must both be non-empty")

    pos_min = float(pos.min())
    neg_max = float(neg.max())
    if pos_min > neg_max:
        return 0.5 * (pos_min + neg_max)

    candidates = np.unique(np.concatenate([pos, neg]))
    best_thresh, best_f1 = float(candidates[0]), -1.0
    for thr in candidates:
        tp = float((pos >= thr).sum())
        fp = float((neg >= thr).sum())
        fn = float((pos < thr).sum())
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thr)
    return best_thresh


@dataclass(frozen=True)
class KWSMatch:
    """A single detected keyword span with both frame indices and seconds."""

    keyword: str
    score: float
    start_frame: int
    end_frame: int
    start_sec: float = 0.0
    end_sec: float = 0.0


class TrainingFreeKWSMatcher:
    """Few-shot template bank with multi-scale sliding-window matching and Temporal IoU NMS."""

    def __init__(
        self,
        output_length: int = 8,
        projector: SpeakerSubspaceProjector | None = None,
        resample: str = "arc",
    ) -> None:
        self.output_length = output_length
        self.projector = projector
        self.resample = resample
        self._templates: dict[str, np.ndarray] = {}

    def _prepare(self, frames: np.ndarray) -> np.ndarray:
        arr = np.asarray(frames, dtype=np.float64)
        return self.projector.transform(arr) if self.projector is not None else arr

    def enroll(self, keyword: str, trajectories: Iterable[np.ndarray]) -> None:
        """Enroll a keyword from one or more `[T, D]` trajectories."""
        vecs = [
            acoustic_fingerprint(self._prepare(seq), self.output_length, self.resample)
            for seq in trajectories
        ]
        if not vecs:
            raise ValueError("enroll requires at least one trajectory")
        self._templates[keyword] = l2_normalize(np.mean(np.stack(vecs), axis=0))

    def match_utterance(self, frames: np.ndarray) -> list[tuple[str, float]]:
        """Score an utterance trajectory against all enrolled templates."""
        if not self._templates:
            return []
        vec = acoustic_fingerprint(self._prepare(frames), self.output_length, self.resample)
        scores = [(kw, float(np.dot(vec, tmpl))) for kw, tmpl in self._templates.items()]
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores

    def scan_stream(
        self,
        stream_frames: np.ndarray,
        window_length: int = 20,
        scales: Sequence[float] = (0.75, 1.0, 1.25),
        hop: int = 2,
        threshold: float = 0.55,
        iou_threshold: float = 0.4,
        frame_hop_sec: float = 0.06,
    ) -> list[KWSMatch]:
        """Slide multi-scale windows over a [T, D] stream, deduplicate via Temporal IoU NMS,
        and convert `[start_frame, end_frame)` to `[start_sec, end_sec)` via `frame_hop_sec`.
        """
        stream = self._prepare(stream_frames)
        total = len(stream)
        candidates: list[KWSMatch] = []
        for scale in scales:
            win = max(4, int(round(window_length * scale)))
            if win > total:
                continue
            for start in range(0, total - win + 1, max(1, hop)):
                end = start + win
                vec = acoustic_fingerprint(stream[start:end], self.output_length, self.resample)
                best_kw, best_score = "", -1.0
                for kw, tmpl in self._templates.items():
                    s = float(np.dot(vec, tmpl))
                    if s > best_score:
                        best_kw, best_score = kw, s
                if best_score >= threshold:
                    candidates.append(
                        KWSMatch(
                            keyword=best_kw,
                            score=best_score,
                            start_frame=start,
                            end_frame=end,
                            start_sec=round(start * frame_hop_sec, 4),
                            end_sec=round(end * frame_hop_sec, 4),
                        )
                    )

        candidates.sort(key=lambda m: m.score, reverse=True)
        kept: list[KWSMatch] = []
        for cand in candidates:
            if all(
                temporal_iou(cand.start_frame, cand.end_frame, prev.start_frame, prev.end_frame)
                < iou_threshold
                for prev in kept
            ):
                kept.append(cand)
        kept.sort(key=lambda m: m.start_frame)
        return kept
