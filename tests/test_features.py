from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudlens.data import SimulationConfig, generate_transactions
from fraudlens.features import build_features
from fraudlens.schema import FEATURES


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return generate_transactions(SimulationConfig(accounts=350, days=70, seed=21))


def test_feature_order_and_alignment(frame: pd.DataFrame) -> None:
    features, meta = build_features(frame)
    assert tuple(features.columns) == FEATURES
    assert features.index.equals(meta.index)
    assert len(features) == len(frame)
    assert np.isfinite(features.to_numpy()).all()
    assert meta["txn_id"].tolist() == frame["txn_id"].tolist()


def test_first_transaction_has_no_history(frame: pd.DataFrame) -> None:
    features, meta = build_features(frame)
    first = meta.groupby("account_id", sort=False).head(1).index
    subset = features.loc[first]
    assert (subset["prior_txn_count"] == 0).all()
    assert (subset["txn_count_1h"] == 0).all()
    assert (subset["txn_count_24h"] == 0).all()
    assert (subset["amount_z_account"] == 0).all()


def test_windows_exclude_the_current_transaction(frame: pd.DataFrame) -> None:
    features, meta = build_features(frame)
    merged = meta.drop(columns=["amount_usd"]).join(features)
    account = merged["account_id"].value_counts().index[0]
    rows = merged.loc[merged["account_id"] == account].sort_values("timestamp")
    for position in range(1, len(rows)):
        current = rows.iloc[position]
        earlier = rows.iloc[:position]
        expected_1h = int(
            (earlier["timestamp"] > current["timestamp"] - pd.Timedelta(hours=1)).sum()
        )
        expected_24h = int(
            (earlier["timestamp"] > current["timestamp"] - pd.Timedelta(hours=24)).sum()
        )
        expected_sum = float(
            earlier.loc[
                earlier["timestamp"] > current["timestamp"] - pd.Timedelta(hours=24),
                "amount_usd",
            ].sum()
        )
        assert int(current["txn_count_1h"]) == expected_1h
        assert int(current["txn_count_24h"]) == expected_24h
        assert current["amount_sum_24h"] == pytest.approx(expected_sum, abs=1e-6)


def test_no_lookahead_by_prefix_rebuild(frame: pd.DataFrame) -> None:
    cutoff = frame["timestamp"].quantile(0.6)
    prefix = frame.loc[frame["timestamp"] <= cutoff]
    full_features, full_meta = build_features(frame)
    prefix_features, _ = build_features(prefix)
    shared = prefix.index
    full_shared = full_features.loc[shared]
    pd.testing.assert_frame_equal(full_shared, prefix_features.loc[shared])
    assert set(full_meta.loc[shared, "txn_id"]) == set(prefix["txn_id"])


def test_encoded_categories_and_flags(frame: pd.DataFrame) -> None:
    features = build_features(frame)[0]
    assert set(features["avs_risk"].unique()) <= {0.0, 1.0, 2.0}
    assert set(features["cvv_risk"].unique()) <= {0.0, 1.0, 2.0}
    assert set(features["channel_code"].unique()) <= {0.0, 1.0, 2.0}
    assert set(features["is_weekend"].unique()) <= {0.0, 1.0}
    assert (features["amount_usd"] > 0).all()
    assert (features["amount_to_median"] >= 0).all()


def test_validation_errors(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        build_features(frame.drop(columns=["device_first_seen"]))
    with pytest.raises(ValueError, match="no rows"):
        build_features(frame.iloc[0:0])
