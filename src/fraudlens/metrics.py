"""Threshold selection, discrimination metrics, and calibration bins."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)


@dataclass
class Evaluation:
    threshold: float
    average_precision: float
    roc_auc: float
    brier: float
    log_loss: float
    precision: float
    recall: float
    f1: float
    alerts: int
    support: int
    confusion: dict[str, int] = field(default_factory=dict)
    calibration: list[dict[str, float]] = field(default_factory=list)
    top_fractions: dict[str, dict[str, float]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "threshold": round(self.threshold, 6),
            "average_precision": round(self.average_precision, 6),
            "roc_auc": round(self.roc_auc, 6),
            "brier": round(self.brier, 6),
            "log_loss": round(self.log_loss, 6),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
            "alerts": self.alerts,
            "positives": self.support,
            "confusion": self.confusion,
            "calibration": self.calibration,
            "top_fractions": self.top_fractions,
        }


def select_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Return the threshold on the validation window that maximises F1."""
    positives = int(np.sum(y_true))
    if positives == 0:
        return 0.5, 0.0
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(precision),
        where=denominator > 0,
    )
    best = int(np.argmax(f1))
    threshold = float(thresholds[best]) if best < len(thresholds) else 0.5
    threshold = float(np.clip(threshold, 0.001, 0.999))
    return threshold, float(f1[best])


def calibration_bins(
    y_true: np.ndarray, scores: np.ndarray, bins: int = 10
) -> list[dict[str, float]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    result: list[dict[str, float]] = []
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (scores >= lower) & (scores <= upper)
        else:
            mask = (scores >= lower) & (scores < upper)
        count = int(mask.sum())
        if count == 0:
            continue
        result.append(
            {
                "lower": round(float(lower), 3),
                "upper": round(float(upper), 3),
                "count": float(count),
                "mean_prediction": round(float(scores[mask].mean()), 6),
                "observed_rate": round(float(y_true[mask].mean()), 6),
            }
        )
    return result


def evaluate(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Evaluation:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predicted = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predicted, average="binary", labels=[0, 1], zero_division=0
    )
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    both_classes = bool(np.unique(y_true).size == 2)
    return Evaluation(
        threshold=threshold,
        average_precision=float(average_precision_score(y_true, scores)),
        roc_auc=float(roc_auc_score(y_true, scores)) if both_classes else float("nan"),
        brier=float(brier_score_loss(y_true, scores)),
        log_loss=float(log_loss(y_true, np.clip(scores, 1e-9, 1 - 1e-9), labels=[0, 1])),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        alerts=int(predicted.sum()),
        support=int(y_true.sum()),
        confusion={
            "true_negative": int(matrix[0]),
            "false_positive": int(matrix[1]),
            "false_negative": int(matrix[2]),
            "true_positive": int(matrix[3]),
        },
        calibration=calibration_bins(y_true, scores),
        top_fractions=top_fraction_metrics(y_true, scores),
    )


def top_fraction_metrics(
    y_true: np.ndarray, scores: np.ndarray, fractions: tuple[float, ...] = (0.01, 0.05)
) -> dict[str, dict[str, float]]:
    """Precision and recall inside the highest-scoring fraction of the queue."""
    order = np.argsort(scores)[::-1]
    positives = int(np.sum(y_true))
    result: dict[str, dict[str, float]] = {}
    for fraction in fractions:
        size = max(1, round(fraction * len(y_true)))
        selected = order[:size]
        caught = int(y_true[selected].sum())
        result[f"top_{fraction:.0%}"] = {
            "rows": float(size),
            "precision": round(caught / size, 6),
            "recall": round(caught / positives, 6) if positives else 0.0,
        }
    return result


def risk_band(score: float, threshold: float) -> str:
    if score >= threshold:
        return "high"
    if score >= threshold / 2:
        return "medium"
    return "low"
