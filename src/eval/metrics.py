"""Evaluation metrics for shuttlecock tracking.

Metrics follow the TrackNetV2/V3 convention:
- TP: both GT and pred visible, distance ≤ threshold
- TN: both GT and pred invisible
- FP1: both visible, distance > threshold (wrong location)
- FP2: pred visible, GT invisible (hallucinated detection)
- FN: pred invisible, GT visible (missed detection)

All distance thresholds are in pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class FrameLabel:
    """Ground-truth or prediction for a single frame."""

    x: float
    y: float
    visibility: int  # 1 = visible, 0 = not visible


@dataclass
class ConfusionCounts:
    TP: int = 0
    TN: int = 0
    FP1: int = 0  # detected but wrong location
    FP2: int = 0  # hallucinated (pred visible, GT invisible)
    FN: int = 0   # missed (pred invisible, GT visible)

    @property
    def accuracy(self) -> float:
        total = self.TP + self.TN + self.FP1 + self.FP2 + self.FN
        return (self.TP + self.TN) / total if total > 0 else 0.0

    @property
    def precision(self) -> float:
        denom = self.TP + self.FP1 + self.FP2
        return self.TP / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.TP + self.FN
        return self.TP / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def __add__(self, other: ConfusionCounts) -> ConfusionCounts:
        return ConfusionCounts(
            TP=self.TP + other.TP,
            TN=self.TN + other.TN,
            FP1=self.FP1 + other.FP1,
            FP2=self.FP2 + other.FP2,
            FN=self.FN + other.FN,
        )


def classify_frame(
    gt: FrameLabel,
    pred: FrameLabel,
    distance_threshold: float = 4.0,
) -> str:
    """Classify a single frame prediction into TP/TN/FP1/FP2/FN."""
    gt_vis = gt.visibility > 0
    pred_vis = pred.visibility > 0

    if not pred_vis and not gt_vis:
        return "TN"
    if pred_vis and not gt_vis:
        return "FP2"
    if not pred_vis and gt_vis:
        return "FN"

    dist = math.sqrt((pred.x - gt.x) ** 2 + (pred.y - gt.y) ** 2)
    if dist <= distance_threshold:
        return "TP"
    return "FP1"


def compute_metrics(
    gt_frames: Sequence[FrameLabel],
    pred_frames: Sequence[FrameLabel],
    distance_threshold: float = 4.0,
) -> ConfusionCounts:
    """Compute per-frame metrics over a sequence of frames.

    Args:
        gt_frames: ground-truth labels, one per frame
        pred_frames: predictions, one per frame (must match length)
        distance_threshold: pixel distance for TP vs FP1

    Returns:
        ConfusionCounts with aggregated counts
    """
    if len(gt_frames) != len(pred_frames):
        raise ValueError(
            f"Length mismatch: {len(gt_frames)} GT frames vs {len(pred_frames)} pred frames"
        )

    counts = ConfusionCounts()
    for gt, pred in zip(gt_frames, pred_frames):
        label = classify_frame(gt, pred, distance_threshold)
        setattr(counts, label, getattr(counts, label) + 1)
    return counts


def compute_per_rally_metrics(
    rallies_gt: Sequence[Sequence[FrameLabel]],
    rallies_pred: Sequence[Sequence[FrameLabel]],
    distance_threshold: float = 4.0,
) -> tuple[list[ConfusionCounts], ConfusionCounts]:
    """Compute metrics per rally and aggregated across all rallies.

    Args:
        rallies_gt: list of rallies, each a list of GT FrameLabels
        rallies_pred: list of rallies, each a list of pred FrameLabels

    Returns:
        (per_rally_counts, aggregate_counts)
    """
    if len(rallies_gt) != len(rallies_pred):
        raise ValueError(
            f"Rally count mismatch: {len(rallies_gt)} GT vs {len(rallies_pred)} pred"
        )

    per_rally: list[ConfusionCounts] = []
    aggregate = ConfusionCounts()

    for gt_rally, pred_rally in zip(rallies_gt, rallies_pred):
        rally_counts = compute_metrics(gt_rally, pred_rally, distance_threshold)
        per_rally.append(rally_counts)
        aggregate = aggregate + rally_counts

    return per_rally, aggregate


def compute_distance_errors(
    gt_frames: Sequence[FrameLabel],
    pred_frames: Sequence[FrameLabel],
) -> list[float]:
    """Compute pixel distance errors for frames where both GT and pred are visible.

    Useful for analysing error distribution beyond the binary TP/FP1 threshold.
    """
    if len(gt_frames) != len(pred_frames):
        raise ValueError(
            f"Length mismatch: {len(gt_frames)} GT frames vs {len(pred_frames)} pred frames"
        )

    errors: list[float] = []
    for gt, pred in zip(gt_frames, pred_frames):
        if gt.visibility > 0 and pred.visibility > 0:
            dist = math.sqrt((pred.x - gt.x) ** 2 + (pred.y - gt.y) ** 2)
            errors.append(dist)
    return errors
