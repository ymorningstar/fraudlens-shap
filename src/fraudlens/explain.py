"""Exact TreeSHAP attributions, global importance, and per-case reason codes."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap

from .model import ModelBundle, predict_margins


def _normalise_shap(values: Any, rows: int, columns: int) -> np.ndarray:
    if isinstance(values, list):
        values = values[-1]
    array = np.asarray(values, dtype=float)
    if array.ndim == 3:
        array = array[:, :, -1]
    if array.shape != (rows, columns):
        raise ValueError(f"unexpected SHAP shape {array.shape}, wanted {(rows, columns)}")
    return array


def _base_value(explainer: Any) -> float:
    value = np.asarray(explainer.expected_value, dtype=float).ravel()
    return float(value[-1])


def _explainer(bundle: ModelBundle) -> Any:
    if bundle.explainer is None:
        bundle.explainer = shap.TreeExplainer(bundle.booster)
    return bundle.explainer


def shap_values(bundle: ModelBundle, features: pd.DataFrame) -> tuple[np.ndarray, float]:
    subset = features.loc[:, list(bundle.features)]
    explainer = _explainer(bundle)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="LightGBM binary classifier with TreeExplainer shap values output has changed",
            category=UserWarning,
        )
        values = explainer.shap_values(subset, check_additivity=False)
    matrix = _normalise_shap(values, len(subset), len(bundle.features))
    return matrix, _base_value(explainer)


def global_importance(
    bundle: ModelBundle, features: pd.DataFrame, sample: int = 2000
) -> list[dict[str, float | str]]:
    subset = features.loc[:, list(bundle.features)]
    if len(subset) > sample:
        subset = subset.iloc[:sample]
    matrix, _ = shap_values(bundle, subset)
    magnitude = np.abs(matrix).mean(axis=0)
    order = np.argsort(magnitude)[::-1]
    return [
        {"feature": bundle.features[index], "mean_abs_shap": round(float(magnitude[index]), 6)}
        for index in order
    ]


@dataclass
class LocalExplanation:
    txn_id: str
    probability: float
    base_value: float
    margin: float
    contributions: list[dict[str, Any]]
    top: list[dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "txn_id": self.txn_id,
            "probability": round(self.probability, 6),
            "base_value": round(self.base_value, 6),
            "margin": round(self.margin, 6),
            "top": self.top,
        }


def explain_local(
    bundle: ModelBundle,
    features: pd.DataFrame,
    meta: pd.DataFrame,
    txn_id: str,
    top: int = 6,
) -> LocalExplanation:
    matches = meta.index[meta["txn_id"] == txn_id]
    if len(matches) == 0:
        raise ValueError(f"transaction not found: {txn_id}")
    if top < 1:
        raise ValueError("top must be at least 1")
    index = matches[0]
    row = features.loc[[index]]
    matrix, base = shap_values(bundle, row)
    margin = float(base + matrix[0].sum())
    model_margin = float(predict_margins(bundle, row)[0])
    if not np.isclose(margin, model_margin, atol=1e-4):
        raise ValueError(
            f"SHAP additivity failed: reconstructed {margin:.6f}, model {model_margin:.6f}"
        )
    probability = float(1.0 / (1.0 + np.exp(-margin)))
    values = row.iloc[0]
    contributions: list[dict[str, Any]] = [
        {
            "feature": feature,
            "value": float(values[feature]),
            "shap": float(matrix[0][position]),
        }
        for position, feature in enumerate(bundle.features)
    ]
    ranked = sorted(contributions, key=lambda item: abs(item["shap"]), reverse=True)
    top_items: list[dict[str, Any]] = []
    for item in ranked[:top]:
        direction = "raised" if item["shap"] > 0 else "lowered"
        top_items.append(
            {
                "feature": item["feature"],
                "value": round(item["value"], 6),
                "shap": round(item["shap"], 6),
                "effect": f"{direction} risk by {abs(item['shap']):.3f} log-odds",
            }
        )
    return LocalExplanation(txn_id, probability, base, margin, contributions, top_items)
