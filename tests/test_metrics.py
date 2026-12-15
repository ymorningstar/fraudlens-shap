from __future__ import annotations

import math

import numpy as np
import pytest

from fraudlens.metrics import calibration_bins, evaluate, risk_band, select_threshold


def test_perfect_separation() -> None:
    labels = np.array([0] * 90 + [1] * 10)
    scores = np.concatenate([np.linspace(0.0, 0.2, 90), np.linspace(0.8, 1.0, 10)])
    threshold, f1 = select_threshold(labels, scores)
    assert 0.2 <= threshold <= 0.8
    assert f1 == pytest.approx(1.0)
    evaluation = evaluate(labels, scores, threshold)
    assert evaluation.average_precision == pytest.approx(1.0)
    assert evaluation.roc_auc == pytest.approx(1.0)
    assert evaluation.precision == pytest.approx(1.0)
    assert evaluation.recall == pytest.approx(1.0)
    assert evaluation.confusion == {
        "true_negative": 90,
        "false_positive": 0,
        "false_negative": 0,
        "true_positive": 10,
    }


def test_threshold_selection_balances_precision_and_recall() -> None:
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.6, 0.4, 0.9])
    threshold, _ = select_threshold(labels, scores)
    evaluation = evaluate(labels, scores, threshold)
    assert evaluation.f1 == pytest.approx(0.8)
    assert evaluation.alerts >= 1


def test_calibration_bins_cover_scored_rows() -> None:
    labels = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.05, 0.15, 0.85, 0.95, 0.55, 0.65])
    bins = calibration_bins(labels, scores)
    assert sum(int(bucket["count"]) for bucket in bins) == len(labels)
    assert all(0 <= bucket["mean_prediction"] <= 1 for bucket in bins)
    assert all(0 <= bucket["observed_rate"] <= 1 for bucket in bins)


def test_metrics_without_positives_do_not_crash() -> None:
    labels = np.zeros(20, dtype=int)
    scores = np.linspace(0.1, 0.9, 20)
    threshold, f1 = select_threshold(labels, scores)
    assert threshold == 0.5
    assert f1 == 0.0
    evaluation = evaluate(labels, scores, threshold)
    assert math.isnan(evaluation.roc_auc)
    assert evaluation.average_precision == 0.0


def test_risk_bands_follow_the_threshold() -> None:
    assert risk_band(0.9, 0.6) == "high"
    assert risk_band(0.4, 0.6) == "medium"
    assert risk_band(0.1, 0.6) == "low"


def test_top_fraction_metrics() -> None:
    labels = np.array([0] * 90 + [1] * 10)
    scores = np.concatenate([np.linspace(0.0, 0.2, 90), np.linspace(0.8, 1.0, 10)])
    evaluation = evaluate(labels, scores, 0.5)
    top = evaluation.top_fractions
    assert top["top_1%"]["rows"] == 1
    assert top["top_1%"]["precision"] == pytest.approx(1.0)
    assert top["top_5%"]["recall"] == pytest.approx(0.5)
    assert top["top_5%"]["precision"] == pytest.approx(1.0)
