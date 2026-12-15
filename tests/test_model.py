from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudlens.data import SimulationConfig, generate_transactions
from fraudlens.features import build_features
from fraudlens.metrics import evaluate
from fraudlens.model import (
    ModelBundle,
    load_model,
    metadata_path,
    predict_scores,
    save_model,
    train_model,
)
from fraudlens.schema import FEATURES
from fraudlens.splits import TemporalSplit, temporal_split


def test_training_metadata_and_threshold(
    dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit],
    trained: ModelBundle,
) -> None:
    _, features, meta, split = dataset
    assert trained.backend == "lightgbm"
    assert trained.features == FEATURES
    assert 0 < trained.threshold < 1
    assert trained.metadata["train_rows"] == int(split.train.sum())
    assert trained.metadata["features"] == list(FEATURES)
    scores = predict_scores(trained, features[split.test])
    assert scores.shape == (int(split.test.sum()),)
    assert ((scores >= 0) & (scores <= 1)).all()
    evaluation = evaluate(meta[split.test]["is_fraud"].to_numpy(dtype=int), scores, trained.threshold)
    assert evaluation.average_precision > 0.1
    assert 0.6 < evaluation.roc_auc <= 1.0


def test_lightgbm_round_trip(
    dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit],
    trained: ModelBundle,
    tmp_path: Path,
) -> None:
    _, features, _, split = dataset
    path = save_model(trained, tmp_path / "model.txt")
    assert path.exists()
    assert metadata_path(path).exists()
    restored = load_model(path)
    assert restored.features == trained.features
    assert restored.threshold == trained.threshold
    original = predict_scores(trained, features[split.test])
    replayed = predict_scores(restored, features[split.test])
    assert np.allclose(original, replayed, atol=1e-9)


def test_xgboost_backend_round_trip(dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit], tmp_path: Path) -> None:
    _, features, meta, split = dataset
    labels = meta["is_fraud"].to_numpy(dtype=int)
    bundle = train_model(
        features[split.train],
        labels[split.train],
        features[split.validation],
        labels[split.validation],
        backend="xgboost",
        seed=5,
    )
    assert bundle.backend == "xgboost"
    scores = predict_scores(bundle, features[split.test])
    assert ((scores >= 0) & (scores <= 1)).all()
    path = save_model(bundle, tmp_path / "model.json")
    restored = load_model(path)
    assert np.allclose(scores, predict_scores(restored, features[split.test]), atol=1e-9)


def test_unknown_backend_is_rejected(
    dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit],
) -> None:
    _, features, meta, split = dataset
    labels = meta["is_fraud"].to_numpy(dtype=int)
    with pytest.raises(ValueError, match="unknown backend"):
        train_model(
            features[split.train],
            labels[split.train],
            features[split.validation],
            labels[split.validation],
            backend="catboost",
        )


def test_scoring_guards(
    dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit],
    trained: ModelBundle,
) -> None:
    _, features, _, split = dataset
    with pytest.raises(ValueError, match="missing feature columns"):
        predict_scores(trained, features[split.test].drop(columns=["geo_mismatch"]))
    broken = features[split.test].copy()
    broken.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        predict_scores(trained, broken)


def test_missing_model_files_are_reported(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="model not found"):
        load_model(tmp_path / "absent.txt")


def test_training_rejects_a_split_without_fraud() -> None:
    frame = generate_transactions(SimulationConfig(accounts=200, days=40, seed=2))
    features, meta = build_features(frame)
    labels = meta["is_fraud"].to_numpy(dtype=int)
    split = temporal_split(meta)
    labels = labels.copy()
    labels[split.train] = 0
    with pytest.raises(ValueError, match="no fraud"):
        train_model(
            features[split.train],
            labels[split.train],
            features[split.validation],
            labels[split.validation],
        )
