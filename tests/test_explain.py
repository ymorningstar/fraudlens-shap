from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fraudlens.explain import explain_local, global_importance, shap_values
from fraudlens.model import ModelBundle, predict_scores
from fraudlens.schema import FEATURES
from fraudlens.splits import TemporalSplit


def test_global_importance_is_ranked_and_complete(
    dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit],
    trained: ModelBundle,
) -> None:
    _, features, _, split = dataset
    importance = global_importance(trained, features[split.test])
    assert len(importance) == len(FEATURES)
    assert {row["feature"] for row in importance} == set(FEATURES)
    values = [float(row["mean_abs_shap"]) for row in importance]
    assert values == sorted(values, reverse=True)
    assert all(value >= 0 for value in values)


def test_local_explanation_is_additive(
    dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit],
    trained: ModelBundle,
) -> None:
    _, features, meta, split = dataset
    test_index = meta.index[split.test][0]
    txn_id = str(meta.loc[test_index, "txn_id"])
    explanation = explain_local(trained, features, meta, txn_id)
    assert explanation.txn_id == txn_id
    assert len(explanation.contributions) == len(FEATURES)
    total = explanation.base_value + sum(item["shap"] for item in explanation.contributions)
    assert total == pytest.approx(explanation.margin, abs=1e-4)
    assert 0 <= explanation.probability <= 1
    expected = 1 / (1 + math.exp(-explanation.margin))
    assert explanation.probability == pytest.approx(expected, abs=1e-9)
    assert 1 <= len(explanation.top) <= 6


def test_explanation_matches_model_score(
    dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit],
    trained: ModelBundle,
) -> None:
    _, features, meta, split = dataset
    index = meta.index[split.test][0]
    txn_id = str(meta.loc[index, "txn_id"])
    explanation = explain_local(trained, features, meta, txn_id)
    score = predict_scores(trained, features.loc[[index]])[0]
    assert explanation.probability == pytest.approx(float(score), abs=1e-4)


def test_unknown_transaction_and_bad_top(
    dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit],
    trained: ModelBundle,
) -> None:
    _, features, meta, _ = dataset
    with pytest.raises(ValueError, match="transaction not found"):
        explain_local(trained, features, meta, "T99999999")
    txn_id = str(meta["txn_id"].iloc[0])
    with pytest.raises(ValueError, match="top"):
        explain_local(trained, features, meta, txn_id, top=0)


def test_shap_matrix_shape(
    dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit],
    trained: ModelBundle,
) -> None:
    _, features, _, split = dataset
    subset = features[split.test].head(25)
    values, base = shap_values(trained, subset)
    assert values.shape == (25, len(FEATURES))
    assert np.isfinite(values).all()
    assert isinstance(base, float)
