"""Smoke test: run TrackNetV3 on a single rally and report metrics.

Usage:
    python scripts/smoke_test_tracknetv3.py \
        --config configs/local.yaml \
        --tracknet_weights weights/ckpts/TrackNet_best.pt \
        --inpaintnet_weights weights/ckpts/InpaintNet_best.pt \
        --rally_id 1_05_02 \
        --match test/match1

Requires:
    - dataset_root in the config pointing to the TrackNetV2 dataset
    - Pretrained weights downloaded to weights/ckpts/
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

# Project root on sys.path so src is importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config
from src.eval.metrics import (
    ConfusionCounts,
    FrameLabel,
    compute_distance_errors,
    compute_metrics,
)
from src.seed import set_seed
from src.trackers.tracknetv3 import FramePrediction, TrackNetV3Config, TrackNetV3Tracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("smoke_test")


def load_gt_labels(csv_path: Path) -> list[FrameLabel]:
    """Load ground-truth CSV (Frame, Visibility, X, Y) into FrameLabel list."""
    df = pd.read_csv(csv_path).sort_values("Frame").fillna(0)
    labels = []
    for _, row in df.iterrows():
        labels.append(FrameLabel(
            x=float(row["X"]),
            y=float(row["Y"]),
            visibility=int(row["Visibility"]),
        ))
    return labels


def predictions_to_labels(preds: list[FramePrediction]) -> list[FrameLabel]:
    """Convert tracker output to FrameLabel list."""
    return [
        FrameLabel(x=float(p.x), y=float(p.y), visibility=p.visibility)
        for p in preds
    ]


def main():
    parser = argparse.ArgumentParser(description="Smoke test TrackNetV3 on one rally")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--tracknet_weights", type=str, required=True)
    parser.add_argument("--inpaintnet_weights", type=str, default="")
    parser.add_argument("--match", type=str, default="Test/match1",
                        help="Match path relative to dataset_root (e.g. Test/match1)")
    parser.add_argument("--rally_id", type=str, default="1_05_02")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distance_threshold", type=float, default=4.0,
                        help="Pixel distance threshold (in TrackNet input coords 288x512)")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    set_seed(args.seed)

    dataset_root = Path(cfg.dataset_root)
    if not dataset_root.exists():
        logger.error("dataset_root does not exist: %s", dataset_root)
        sys.exit(1)

    match_dir = dataset_root / args.match
    video_path = match_dir / "video" / f"{args.rally_id}.mp4"
    csv_path = match_dir / "csv" / f"{args.rally_id}_ball.csv"

    # Prefer corrected labels if available (TrackNetV3 ships corrected test labels)
    corrected_csv_dir = PROJECT_ROOT / "third_party" / "TrackNetV3" / "corrected_test_label"
    match_name = args.match.split("/")[-1]
    corrected_csv = corrected_csv_dir / match_name / "corrected_csv" / f"{args.rally_id}_ball.csv"
    if corrected_csv.exists():
        logger.info("Using corrected labels: %s", corrected_csv)
        csv_path = corrected_csv

    if not video_path.exists():
        logger.error("Video not found: %s", video_path)
        sys.exit(1)
    if not csv_path.exists():
        logger.error("Label CSV not found: %s", csv_path)
        sys.exit(1)

    logger.info("Video: %s", video_path)
    logger.info("Labels: %s (%d lines)", csv_path, sum(1 for _ in open(csv_path)) - 1)

    # Load ground truth
    gt_labels = load_gt_labels(csv_path)
    logger.info("GT frames: %d, visible: %d",
                len(gt_labels), sum(1 for g in gt_labels if g.visibility > 0))

    # Run tracker
    tracker_cfg = TrackNetV3Config(
        tracknet_weights=args.tracknet_weights,
        inpaintnet_weights=args.inpaintnet_weights if args.inpaintnet_weights else None,
        batch_size=16,
        eval_mode="weight",
    )

    logger.info("Loading TrackNetV3...")
    tracker = TrackNetV3Tracker(tracker_cfg)

    logger.info("Running inference on %s...", video_path.name)
    t0 = time.time()
    predictions = tracker.predict(video_path)
    elapsed = time.time() - t0
    logger.info("Inference done in %.1fs (%d frames, %.1f FPS)",
                elapsed, len(predictions), len(predictions) / elapsed if elapsed > 0 else 0)

    # Align lengths
    pred_labels = predictions_to_labels(predictions)
    if len(pred_labels) != len(gt_labels):
        logger.warning("Length mismatch: %d predictions vs %d GT frames. Truncating to min.",
                        len(pred_labels), len(gt_labels))
        min_len = min(len(pred_labels), len(gt_labels))
        pred_labels = pred_labels[:min_len]
        gt_labels = gt_labels[:min_len]

    # Compute metrics
    # Note: TrackNetV3's threshold of 4.0 is in its internal 288x512 resolution.
    # Our GT and predictions are in original video resolution (1280x720).
    # Scale threshold accordingly.
    w_scale = 1280 / 512
    h_scale = 720 / 288
    avg_scale = (w_scale + h_scale) / 2
    scaled_threshold = args.distance_threshold * avg_scale
    logger.info("Distance threshold: %.1f (internal) -> %.1f px (original resolution)",
                args.distance_threshold, scaled_threshold)

    counts = compute_metrics(gt_labels, pred_labels, distance_threshold=scaled_threshold)
    errors = compute_distance_errors(gt_labels, pred_labels)

    # Report
    print("\n" + "=" * 60)
    print(f"SMOKE TEST RESULTS — Rally {args.rally_id}")
    print("=" * 60)
    print(f"Frames:     {len(gt_labels)}")
    print(f"GT visible: {sum(1 for g in gt_labels if g.visibility > 0)}")
    print(f"Pred visible: {sum(1 for p in pred_labels if p.visibility > 0)}")
    print(f"Threshold:  {scaled_threshold:.1f} px (original res)")
    print()
    print(f"TP:  {counts.TP}")
    print(f"TN:  {counts.TN}")
    print(f"FP1: {counts.FP1} (detected, wrong location)")
    print(f"FP2: {counts.FP2} (hallucinated)")
    print(f"FN:  {counts.FN} (missed)")
    print()
    print(f"Accuracy:  {counts.accuracy:.4f}")
    print(f"Precision: {counts.precision:.4f}")
    print(f"Recall:    {counts.recall:.4f}")
    print(f"F1:        {counts.f1:.4f}")

    if errors:
        import numpy as np
        errors_arr = np.array(errors)
        print()
        print(f"Distance errors (visible frames with detections):")
        print(f"  Mean:   {errors_arr.mean():.2f} px")
        print(f"  Median: {np.median(errors_arr):.2f} px")
        print(f"  Std:    {errors_arr.std():.2f} px")
        print(f"  Max:    {errors_arr.max():.2f} px")
        print(f"  <5px:   {(errors_arr < 5).sum()}/{len(errors_arr)} "
              f"({(errors_arr < 5).mean() * 100:.1f}%)")
        print(f"  <10px:  {(errors_arr < 10).sum()}/{len(errors_arr)} "
              f"({(errors_arr < 10).mean() * 100:.1f}%)")

    print("=" * 60)


if __name__ == "__main__":
    main()
