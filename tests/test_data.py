from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fraudlens.data import SimulationConfig, generate_transactions, load_transactions, write_dataset
from fraudlens.features import build_features
from fraudlens.schema import RAW_COLUMNS, validate_raw


@pytest.fixture(scope="module")
def small() -> pd.DataFrame:
    return generate_transactions(SimulationConfig(accounts=250, days=60, seed=3))


def test_generator_is_deterministic() -> None:
    first = generate_transactions(SimulationConfig(accounts=120, days=45, seed=9))
    second = generate_transactions(SimulationConfig(accounts=120, days=45, seed=9))
    pd.testing.assert_frame_equal(first, second)


def test_columns_and_ordering(small: pd.DataFrame) -> None:
    assert tuple(small.columns) == RAW_COLUMNS
    assert small["txn_id"].is_unique
    assert small["timestamp"].is_monotonic_increasing
    assert small["is_fraud"].isin([0, 1]).all()


def test_realised_fraud_rate_is_near_target() -> None:
    frame = generate_transactions(
        SimulationConfig(accounts=1200, days=120, seed=13, target_fraud_rate=0.03)
    )
    rate = float(frame["is_fraud"].mean())
    assert 0.018 < rate < 0.045


def test_device_first_seen_precedes_its_transactions(small: pd.DataFrame) -> None:
    assert (small["device_first_seen"] <= small["timestamp"]).all()
    per_device = small.groupby("device_id")["timestamp"].min()
    first = small.groupby("device_id")["device_first_seen"].first()
    assert (first <= per_device).all()


def test_amounts_and_identifiers_are_plausible(small: pd.DataFrame) -> None:
    assert (small["amount_usd"] > 0).all()
    assert (small["amount_usd"] <= 5000).all()
    assert small["txn_id"].str.match(r"^T\d{8}$").all()
    assert small["account_id"].str.match(r"^A\d{6}$").all()


def test_write_and_load_round_trip(small: pd.DataFrame, tmp_path: Path) -> None:
    target = write_dataset(small, tmp_path / "nested" / "transactions.csv")
    loaded = load_transactions(target)
    assert len(loaded) == len(small)
    assert list(loaded.columns) == list(RAW_COLUMNS)
    pd.testing.assert_series_equal(loaded["is_fraud"], small["is_fraud"], check_names=False)
    assert loaded["timestamp"].dt.tz is not None


def test_missing_columns_are_rejected(small: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_raw(small.drop(columns=["cvv_result"]))


def test_bad_columns_are_rejected(small: pd.DataFrame) -> None:
    duplicate = small.copy()
    duplicate.loc[duplicate.index[1], "txn_id"] = duplicate.loc[duplicate.index[0], "txn_id"]
    with pytest.raises(ValueError, match="unique"):
        validate_raw(duplicate)

    negative = small.copy()
    negative.loc[negative.index[0], "amount_usd"] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        validate_raw(negative)

    label = small.copy()
    label.loc[label.index[0], "is_fraud"] = 2
    with pytest.raises(ValueError, match="0 or 1"):
        validate_raw(label)

    category = small.copy()
    category.loc[category.index[0], "merchant_category"] = "unlisted"
    with pytest.raises(ValueError, match="unknown values"):
        validate_raw(category)

    negative_count = small.copy()
    negative_count.loc[negative_count.index[0], "failed_logins_24h"] = -2
    with pytest.raises(ValueError, match="non-negative"):
        validate_raw(negative_count)

    flag = small.copy()
    flag.loc[flag.index[0], "promo_used"] = 3
    with pytest.raises(ValueError, match="0 or 1"):
        validate_raw(flag)


def test_shipped_example_is_usable() -> None:
    frame = load_transactions(Path(__file__).resolve().parents[1] / "examples" / "transactions-sample.csv")
    validate_raw(frame)
    features, meta = build_features(frame)
    assert len(features) == len(frame) == len(meta)
    assert features.notna().all().all()


def test_configuration_guards() -> None:
    with pytest.raises(ValueError):
        generate_transactions(SimulationConfig(accounts=5))
    with pytest.raises(ValueError):
        generate_transactions(SimulationConfig(days=10))
