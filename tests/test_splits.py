from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudlens.data import SimulationConfig, generate_transactions
from fraudlens.features import build_features
from fraudlens.splits import temporal_split


@pytest.fixture(scope="module")
def meta() -> pd.DataFrame:
    raw = generate_transactions(SimulationConfig(accounts=300, days=60, seed=8))
    return build_features(raw)[1]


def test_windows_are_ordered_and_disjoint(meta: pd.DataFrame) -> None:
    split = temporal_split(meta)
    assert not np.any(split.train & split.validation)
    assert not np.any(split.train & split.test)
    assert not np.any(split.validation & split.test)
    assert split.train.sum() + split.validation.sum() + split.test.sum() == len(meta)
    assert meta.loc[split.train, "timestamp"].max() < meta.loc[split.validation, "timestamp"].min()
    assert meta.loc[split.validation, "timestamp"].max() < meta.loc[split.test, "timestamp"].min()


def test_counts_match_masks(meta: pd.DataFrame) -> None:
    split = temporal_split(meta)
    labels = meta["is_fraud"].to_numpy(dtype=int)
    for name, mask in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        assert split.counts[name]["rows"] == int(mask.sum())
        assert split.counts[name]["fraud"] == int(labels[mask].sum())


def test_fraction_validation(meta: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        temporal_split(meta, train_fraction=0.99)
    with pytest.raises(ValueError):
        temporal_split(meta, train_fraction=0.5, validation_fraction=0.6)
    with pytest.raises(ValueError):
        temporal_split(meta, train_fraction=0.05)


def test_describe_reports_iso_boundaries(meta: pd.DataFrame) -> None:
    description = temporal_split(meta).describe()
    assert str(description["train_end"]).endswith("+00:00")
    assert str(description["validation_end"]).endswith("+00:00")
    assert set(description["counts"]) == {"train", "validation", "test"}
