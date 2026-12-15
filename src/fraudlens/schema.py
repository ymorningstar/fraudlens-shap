"""Column contracts, category codes, and dataset validation."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

RAW_COLUMNS: tuple[str, ...] = (
    "txn_id",
    "account_id",
    "timestamp",
    "amount_usd",
    "merchant_category",
    "merchant_country",
    "ip_country",
    "device_id",
    "device_first_seen",
    "account_country",
    "signup_at",
    "billing_country",
    "shipping_country",
    "email_domain_age_days",
    "avs_result",
    "cvv_result",
    "failed_logins_24h",
    "prior_chargebacks",
    "promo_used",
    "channel",
    "is_3ds",
    "is_fraud",
)

FEATURES: tuple[str, ...] = (
    "amount_usd",
    "amount_log",
    "amount_z_account",
    "amount_to_median",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "account_age_days",
    "txn_count_1h",
    "txn_count_24h",
    "amount_sum_24h",
    "unique_devices_7d",
    "unique_ips_7d",
    "device_age_days",
    "geo_mismatch",
    "billing_shipping_mismatch",
    "email_domain_age_days",
    "is_3ds",
    "avs_risk",
    "cvv_risk",
    "failed_logins_24h",
    "prior_chargebacks",
    "promo_used",
    "channel_code",
    "merchant_risk",
    "prior_txn_count",
)

COUNTRIES: tuple[str, ...] = ("EG", "AE", "SA", "GB", "US", "DE")
COUNTRY_WEIGHTS: tuple[float, ...] = (0.30, 0.20, 0.20, 0.10, 0.10, 0.10)

MERCHANT_RISK: dict[str, float] = {
    "grocery": 0.05,
    "fashion": 0.15,
    "home": 0.10,
    "streaming": 0.08,
    "electronics": 0.45,
    "travel": 0.35,
    "gaming": 0.40,
    "gift_cards": 0.75,
    "crypto": 0.85,
}

BASE_CATEGORY_WEIGHTS: tuple[float, ...] = (0.15, 0.20, 0.08, 0.10, 0.18, 0.12, 0.10, 0.05, 0.02)

AVS_RISK: dict[str, float] = {"Y": 0.0, "U": 1.0, "N": 2.0}
CVV_RISK: dict[str, float] = {"M": 0.0, "U": 1.0, "N": 2.0}
CHANNEL_CODE: dict[str, float] = {"ios": 0.0, "android": 1.0, "web": 2.0}

DOMAINS: tuple[tuple[str, int, float], ...] = (
    ("gmail.com", 6800, 0.34),
    ("outlook.com", 6400, 0.17),
    ("yahoo.com", 7000, 0.13),
    ("icloud.com", 5200, 0.10),
    ("hotmail.com", 6900, 0.08),
    ("proton.me", 1600, 0.06),
    ("mail.ru", 900, 0.04),
    ("company.eg", 2400, 0.04),
    ("tempmail.xyz", 4, 0.03),
    ("guerrillamail.com", 11, 0.01),
)


def missing_columns(frame: pd.DataFrame, columns: Iterable[str] = RAW_COLUMNS) -> list[str]:
    return [column for column in columns if column not in frame.columns]


def validate_raw(frame: pd.DataFrame) -> None:
    missing = missing_columns(frame)
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("dataset has no rows")
    if frame["txn_id"].duplicated().any():
        raise ValueError("txn_id must be unique")
    amount = pd.to_numeric(frame["amount_usd"], errors="coerce")
    if amount.isna().any() or (amount < 0).any():
        raise ValueError("amount_usd must be numeric and non-negative")
    for column in ("timestamp", "device_first_seen", "signup_at"):
        parsed = pd.to_datetime(frame[column], errors="coerce", utc=True)
        if parsed.isna().any():
            raise ValueError(f"{column} must contain ISO timestamps")
    labels = pd.to_numeric(frame["is_fraud"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("is_fraud must be 0 or 1")
    categories = {
        "merchant_category": set(MERCHANT_RISK),
        "merchant_country": set(COUNTRIES),
        "ip_country": set(COUNTRIES),
        "account_country": set(COUNTRIES),
        "billing_country": set(COUNTRIES),
        "shipping_country": set(COUNTRIES),
        "avs_result": set(AVS_RISK),
        "cvv_result": set(CVV_RISK),
        "channel": set(CHANNEL_CODE),
    }
    for column, allowed in categories.items():
        unknown = sorted(set(frame[column].astype(str)) - allowed)
        if unknown:
            raise ValueError(f"{column} has unknown values: {', '.join(unknown[:5])}")
    counts = ("failed_logins_24h", "prior_chargebacks")
    for column in counts:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or (values < 0).any():
            raise ValueError(f"{column} must be a non-negative integer")
    for column in ("promo_used", "is_3ds"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not values.isin([0, 1]).all():
            raise ValueError(f"{column} must be 0 or 1")
