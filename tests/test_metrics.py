"""Unit tests for src/eval/metrics.py using hand-crafted toy cases."""

import math
import pytest

from src.eval.metrics import (
    ConfusionCounts,
    FrameLabel,
    classify_frame,
    compute_distance_errors,
    compute_metrics,
    compute_per_rally_metrics,
)


# --- classify_frame ---

class TestClassifyFrame:
    def test_true_positive_exact(self):
        gt = FrameLabel(x=100, y=200, visibility=1)
        pred = FrameLabel(x=100, y=200, visibility=1)
        assert classify_frame(gt, pred, distance_threshold=4.0) == "TP"

    def test_true_positive_within_threshold(self):
        gt = FrameLabel(x=100, y=200, visibility=1)
        pred = FrameLabel(x=103, y=200, visibility=1)  # dist = 3
        assert classify_frame(gt, pred, distance_threshold=4.0) == "TP"

    def test_true_positive_at_boundary(self):
        gt = FrameLabel(x=100, y=200, visibility=1)
        pred = FrameLabel(x=104, y=200, visibility=1)  # dist = 4.0, exactly at threshold
        assert classify_frame(gt, pred, distance_threshold=4.0) == "TP"

    def test_fp1_beyond_threshold(self):
        gt = FrameLabel(x=100, y=200, visibility=1)
        pred = FrameLabel(x=110, y=200, visibility=1)  # dist = 10
        assert classify_frame(gt, pred, distance_threshold=4.0) == "FP1"

    def test_fp1_diagonal(self):
        gt = FrameLabel(x=0, y=0, visibility=1)
        pred = FrameLabel(x=3, y=4, visibility=1)  # dist = 5
        assert classify_frame(gt, pred, distance_threshold=4.0) == "FP1"

    def test_fp2_hallucinated(self):
        gt = FrameLabel(x=0, y=0, visibility=0)
        pred = FrameLabel(x=100, y=200, visibility=1)
        assert classify_frame(gt, pred, distance_threshold=4.0) == "FP2"

    def test_fn_missed(self):
        gt = FrameLabel(x=100, y=200, visibility=1)
        pred = FrameLabel(x=0, y=0, visibility=0)
        assert classify_frame(gt, pred, distance_threshold=4.0) == "FN"

    def test_true_negative(self):
        gt = FrameLabel(x=0, y=0, visibility=0)
        pred = FrameLabel(x=0, y=0, visibility=0)
        assert classify_frame(gt, pred, distance_threshold=4.0) == "TN"

    def test_custom_threshold(self):
        gt = FrameLabel(x=100, y=200, visibility=1)
        pred = FrameLabel(x=110, y=200, visibility=1)  # dist = 10
        assert classify_frame(gt, pred, distance_threshold=10.0) == "TP"
        assert classify_frame(gt, pred, distance_threshold=9.9) == "FP1"


# --- ConfusionCounts ---

class TestConfusionCounts:
    def test_perfect_all_visible(self):
        c = ConfusionCounts(TP=10, TN=0, FP1=0, FP2=0, FN=0)
        assert c.accuracy == 1.0
        assert c.precision == 1.0
        assert c.recall == 1.0
        assert c.f1 == 1.0

    def test_perfect_mixed(self):
        c = ConfusionCounts(TP=5, TN=5, FP1=0, FP2=0, FN=0)
        assert c.accuracy == 1.0
        assert c.precision == 1.0
        assert c.recall == 1.0

    def test_all_missed(self):
        c = ConfusionCounts(TP=0, TN=0, FP1=0, FP2=0, FN=10)
        assert c.accuracy == 0.0
        assert c.precision == 0.0
        assert c.recall == 0.0
        assert c.f1 == 0.0

    def test_all_hallucinated(self):
        c = ConfusionCounts(TP=0, TN=0, FP1=0, FP2=10, FN=0)
        assert c.accuracy == 0.0
        assert c.precision == 0.0

    def test_mixed_errors(self):
        c = ConfusionCounts(TP=7, TN=2, FP1=1, FP2=1, FN=1)
        assert c.accuracy == pytest.approx(9 / 12)
        assert c.precision == pytest.approx(7 / 9)
        assert c.recall == pytest.approx(7 / 8)
        expected_f1 = 2 * (7 / 9) * (7 / 8) / ((7 / 9) + (7 / 8))
        assert c.f1 == pytest.approx(expected_f1)

    def test_add(self):
        a = ConfusionCounts(TP=3, TN=1, FP1=1, FP2=0, FN=2)
        b = ConfusionCounts(TP=2, TN=4, FP1=0, FP2=1, FN=0)
        c = a + b
        assert c.TP == 5
        assert c.TN == 5
        assert c.FP1 == 1
        assert c.FP2 == 1
        assert c.FN == 2

    def test_empty(self):
        c = ConfusionCounts()
        assert c.accuracy == 0.0
        assert c.precision == 0.0
        assert c.recall == 0.0
        assert c.f1 == 0.0


# --- compute_metrics ---

class TestComputeMetrics:
    def test_simple_sequence(self):
        gt = [
            FrameLabel(100, 200, 1),
            FrameLabel(0, 0, 0),
            FrameLabel(150, 250, 1),
            FrameLabel(300, 100, 1),
        ]
        pred = [
            FrameLabel(101, 201, 1),   # TP (dist ~1.4)
            FrameLabel(0, 0, 0),        # TN
            FrameLabel(0, 0, 0),         # FN
            FrameLabel(305, 100, 1),     # FP1 (dist = 5)
        ]
        counts = compute_metrics(gt, pred, distance_threshold=4.0)
        assert counts.TP == 1
        assert counts.TN == 1
        assert counts.FN == 1
        assert counts.FP1 == 1
        assert counts.FP2 == 0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            compute_metrics(
                [FrameLabel(0, 0, 0)],
                [FrameLabel(0, 0, 0), FrameLabel(1, 1, 1)],
            )

    def test_all_invisible(self):
        gt = [FrameLabel(0, 0, 0)] * 5
        pred = [FrameLabel(0, 0, 0)] * 5
        counts = compute_metrics(gt, pred)
        assert counts.TN == 5
        assert counts.accuracy == 1.0


# --- compute_per_rally_metrics ---

class TestPerRallyMetrics:
    def test_two_rallies(self):
        rally1_gt = [FrameLabel(10, 20, 1), FrameLabel(0, 0, 0)]
        rally1_pred = [FrameLabel(10, 20, 1), FrameLabel(0, 0, 0)]  # TP + TN

        rally2_gt = [FrameLabel(50, 60, 1)]
        rally2_pred = [FrameLabel(0, 0, 0)]  # FN

        per_rally, agg = compute_per_rally_metrics(
            [rally1_gt, rally2_gt], [rally1_pred, rally2_pred]
        )
        assert len(per_rally) == 2
        assert per_rally[0].TP == 1
        assert per_rally[0].TN == 1
        assert per_rally[1].FN == 1
        assert agg.TP == 1
        assert agg.TN == 1
        assert agg.FN == 1

    def test_rally_count_mismatch(self):
        with pytest.raises(ValueError, match="Rally count mismatch"):
            compute_per_rally_metrics([[]], [[], []])


# --- compute_distance_errors ---

class TestDistanceErrors:
    def test_basic(self):
        gt = [
            FrameLabel(0, 0, 1),
            FrameLabel(0, 0, 0),  # skip: GT invisible
            FrameLabel(10, 0, 1),
        ]
        pred = [
            FrameLabel(3, 4, 1),  # dist = 5
            FrameLabel(0, 0, 0),  # skip
            FrameLabel(10, 0, 1),  # dist = 0
        ]
        errors = compute_distance_errors(gt, pred)
        assert len(errors) == 2
        assert errors[0] == pytest.approx(5.0)
        assert errors[1] == pytest.approx(0.0)

    def test_pred_invisible_skipped(self):
        gt = [FrameLabel(100, 200, 1)]
        pred = [FrameLabel(0, 0, 0)]  # pred invisible → not in errors
        errors = compute_distance_errors(gt, pred)
        assert len(errors) == 0

    def test_empty(self):
        assert compute_distance_errors([], []) == []
