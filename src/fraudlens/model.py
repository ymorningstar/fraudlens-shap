"""Training, persistence, and scoring for the LightGBM and XGBoost backends."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from .metrics import evaluate, select_threshold
from .schema import FEATURES

BACKENDS = ("lightgbm", "xgboost")
LIGHTGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 150,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "deterministic": True,
    "force_col_wise": True,
    "n_jobs": 2,
    "verbose": -1,
}
XGBOOST_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "min_child_weight": 3,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 2,
}


@dataclass
class ModelBundle:
    backend: str
    booster: Any
    threshold: float
    features: tuple[str, ...]
    metadata: dict[str, Any]
    explainer: Any = None


def _scale_pos_weight(y: np.ndarray) -> float:
    positives = int(np.sum(y))
    negatives = len(y) - positives
    if positives == 0:
        raise ValueError("training split contains no fraud cases")
    return negatives / positives


def _check_backend(backend: str) -> None:
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; choose lightgbm or xgboost")


def train_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_validation: pd.DataFrame,
    y_validation: np.ndarray,
    backend: str = "lightgbm",
    seed: int = 7,
) -> ModelBundle:
    _check_backend(backend)
    missing = [column for column in FEATURES if column not in X_train.columns]
    if missing:
        raise ValueError(f"missing feature columns: {', '.join(missing)}")
    X_train = X_train.loc[:, list(FEATURES)]
    X_validation = X_validation.loc[:, list(FEATURES)]
    if not np.isfinite(X_train.to_numpy()).all() or not np.isfinite(X_validation.to_numpy()).all():
        raise ValueError("training features contain non-finite values")
    weight = _scale_pos_weight(np.asarray(y_train, dtype=int))

    booster: Any
    if backend == "lightgbm":
        model = lgb.LGBMClassifier(
            **LIGHTGBM_PARAMS,
            objective="binary",
            scale_pos_weight=weight,
            random_state=seed,
        )
        model.fit(X_train, y_train)
        booster = model.booster_
        validation_scores = np.asarray(booster.predict(X_validation), dtype=float)
        params = dict(LIGHTGBM_PARAMS)
    else:
        model = xgb.XGBClassifier(
            **XGBOOST_PARAMS,
            objective="binary:logistic",
            eval_metric="aucpr",
            scale_pos_weight=weight,
            random_state=seed,
        )
        model.fit(X_train, y_train)
        booster = model.get_booster()
        validation_scores = _xgb_scores(booster, X_validation)
        params = dict(XGBOOST_PARAMS)

    threshold, validation_f1 = select_threshold(
        np.asarray(y_validation, dtype=int),
        validation_scores,
    )
    validation_metrics = evaluate(
        np.asarray(y_validation, dtype=int),
        validation_scores,
        threshold,
    ).as_dict()
    metadata: dict[str, Any] = {
        "backend": backend,
        "features": list(FEATURES),
        "threshold": threshold,
        "validation_f1": validation_f1,
        "validation": validation_metrics,
        "seed": seed,
        "scale_pos_weight": weight,
        "train_rows": len(X_train),
        "train_fraud": int(np.sum(y_train)),
        "params": params,
        "created_at": datetime.now(UTC).isoformat(),
    }
    return ModelBundle(backend, booster, threshold, FEATURES, metadata)


def _xgb_scores(booster: Any, features: pd.DataFrame) -> np.ndarray:
    matrix = xgb.DMatrix(features, feature_names=list(FEATURES))
    return np.asarray(booster.predict(matrix), dtype=float)


def predict_scores(bundle: ModelBundle, features: pd.DataFrame) -> np.ndarray:
    missing = [column for column in bundle.features if column not in features.columns]
    if missing:
        raise ValueError(f"missing feature columns: {', '.join(missing)}")
    subset = features.loc[:, list(bundle.features)]
    if not np.isfinite(subset.to_numpy()).all():
        raise ValueError("features contain non-finite values")
    if bundle.backend == "lightgbm":
        scores = np.asarray(bundle.booster.predict(subset), dtype=float)
    else:
        scores = _xgb_scores(bundle.booster, subset)
    return np.clip(scores, 0.0, 1.0)


def predict_margins(bundle: ModelBundle, features: pd.DataFrame) -> np.ndarray:
    """Raw model output (log-odds) before the sigmoid, for SHAP additivity checks."""
    subset = features.loc[:, list(bundle.features)]
    if bundle.backend == "lightgbm":
        return np.asarray(bundle.booster.predict(subset, raw_score=True), dtype=float)
    matrix = xgb.DMatrix(subset, feature_names=list(bundle.features))
    return np.asarray(bundle.booster.predict(matrix, output_margin=True), dtype=float)


def metadata_path(path: Path | str) -> Path:
    target = Path(path)
    return target.with_name(f"{target.name}.meta.json")


def save_model(bundle: ModelBundle, path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bundle.booster.save_model(str(target))
    sidecar = metadata_path(target)
    sidecar.write_text(json.dumps(bundle.metadata, indent=2) + "\n", encoding="utf-8")
    return target


def load_model(path: Path | str) -> ModelBundle:
    target = Path(path)
    if not target.exists():
        raise ValueError(f"model not found: {target}")
    sidecar = metadata_path(target)
    if not sidecar.exists():
        raise ValueError(f"model metadata not found: {sidecar}")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    backend = metadata.get("backend")
    _check_backend(str(backend))
    features = tuple(str(value) for value in metadata.get("features", []))
    if not features:
        raise ValueError("model metadata has no feature list")
    booster: Any
    if backend == "lightgbm":
        booster = lgb.Booster(model_file=str(target))
    else:
        booster = xgb.Booster()
        booster.load_model(str(target))
    threshold = float(metadata.get("threshold", 0.5))
    return ModelBundle(str(backend), booster, threshold, features, metadata)
