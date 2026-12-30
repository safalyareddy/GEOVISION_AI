"""Unit tests for the root evaluate.py metric functions (no dataset or checkpoints needed)."""
import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from evaluate import choose_threshold, confusion, water_metrics


def test_counts_and_metrics_hand_computed():
    pred = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    truth = np.array([1, 1, 0, 1, 0, 0, 0, 0], bool)
    c = confusion(pred, truth)
    assert c == {"tp": 2, "fp": 1, "fn": 1, "tn": 4}
    m = water_metrics(c)
    assert m["iou"] == 0.5
    assert m["f1"] == m["precision"] == m["recall"] == pytest.approx(2 / 3)
    assert m["pixel_accuracy"] == 0.75


def test_all_no_water_baseline_has_high_accuracy_but_zero_iou():
    truth = np.arange(100) < 5
    m = water_metrics(confusion(np.zeros(100, bool), truth))
    assert m["pixel_accuracy"] == 0.95
    assert m["iou"] == m["f1"] == m["recall"] == 0
    assert m["precision"] is None


def test_choose_threshold_picks_best_iou():
    probs = np.array([0.9, 0.72, 0.68, 0.1])
    assert choose_threshold(probs, np.array([True, True, False, False])) == 0.7
