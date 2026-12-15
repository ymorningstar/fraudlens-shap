from __future__ import annotations

import pandas as pd
import pytest

from fraudlens.data import SimulationConfig, generate_transactions
from fraudlens.features import build_features
from fraudlens.model import ModelBundle, train_model
from fraudlens.splits import TemporalSplit, temporal_split


@pytest.fixture(scope="session")
def dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit]:
    raw = generate_transactions(SimulationConfig(accounts=600, days=90, seed=5))
    features, meta = build_features(raw)
    split = temporal_split(meta)
    return raw, features, meta, split


@pytest.fixture(scope="session")
def trained(dataset: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TemporalSplit]) -> ModelBundle:
    _, features, meta, split = dataset
    labels = meta["is_fraud"].to_numpy(dtype=int)
    return train_model(
        features[split.train],
        labels[split.train],
        features[split.validation],
        labels[split.validation],
        backend="lightgbm",
        seed=5,
    )
