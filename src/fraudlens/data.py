"""Deterministic card-not-present transaction simulator.

The simulator emits raw events only. Features are built later by ``features.py`` from
strictly earlier events, so label generation and training share the same causal
information set (plus a latent account-compromise state that is never written out).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import (
    BASE_CATEGORY_WEIGHTS,
    COUNTRIES,
    COUNTRY_WEIGHTS,
    DOMAINS,
    MERCHANT_RISK,
    RAW_COLUMNS,
)
from .timeutil import epoch_micros

DAY = pd.Timedelta(days=1)
HOUR_MICROS = 3_600_000_000
DAY_MICROS = 86_400_000_000


@dataclass(frozen=True)
class SimulationConfig:
    accounts: int = 8000
    days: int = 180
    seed: int = 7
    target_fraud_rate: float = 0.022
    start: str = "2025-01-01"


def _category_probabilities(compromised: bool) -> np.ndarray:
    base = np.asarray(BASE_CATEGORY_WEIGHTS, dtype=float)
    if compromised:
        tilted = base * (1.0 + np.asarray([MERCHANT_RISK[name] for name in MERCHANT_RISK]))
        base = tilted / tilted.sum()
    return np.asarray(base / base.sum(), dtype=float)


def _three_way(
    draws: np.ndarray,
    compromised: np.ndarray,
    comp_cuts: tuple[float, float],
    base_cuts: tuple[float, float],
    labels: tuple[str, str, str],
) -> np.ndarray:
    first = np.where(compromised, comp_cuts[0], base_cuts[0])
    second = np.where(compromised, comp_cuts[1], base_cuts[1])
    low, middle, high = labels
    return np.where(draws < first, low, np.where(draws < second, middle, high))


def generate_transactions(config: SimulationConfig = SimulationConfig()) -> pd.DataFrame:
    """Generate a labelled raw transaction frame. Identical inputs give identical output."""
    if config.accounts < 10:
        raise ValueError("accounts must be at least 10")
    if config.days < 30:
        raise ValueError("days must be at least 30")
    if not 0 < config.target_fraud_rate < 0.5:
        raise ValueError("target_fraud_rate must be between 0 and 0.5")

    rng = np.random.default_rng(config.seed)
    start = pd.Timestamp(config.start, tz="UTC")
    count = config.accounts

    accounts = np.array([f"A{index:06d}" for index in range(count)])
    signup_day = rng.integers(0, max(1, config.days // 3), count)
    signup_at = start + pd.to_timedelta(signup_day, unit="D")
    home_country = rng.choice(COUNTRIES, size=count, p=COUNTRY_WEIGHTS)
    domain_index = rng.choice(len(DOMAINS), size=count, p=[row[2] for row in DOMAINS])
    base_amount = rng.lognormal(mean=np.log(70.0), sigma=0.6, size=count)
    txn_rate = rng.gamma(shape=2.0, scale=0.028, size=count)
    prior_chargebacks = rng.poisson(0.06, size=count)
    compromised_account = rng.random(count) < 0.025
    compromise_day = signup_day + rng.integers(
        0, np.maximum(config.days - signup_day, 1), size=count
    )
    compromise_at = start + pd.to_timedelta(compromise_day, unit="D")

    event_days: list[np.ndarray] = []
    event_accounts: list[np.ndarray] = []
    for index in range(count):
        active = np.arange(int(signup_day[index]), config.days)
        if active.size == 0:
            continue
        calendar = start + pd.to_timedelta(active, unit="D")
        weekend = np.where(calendar.day_of_week >= 5, 1.15, 1.0)
        post = compromised_account[index] & (active >= int(compromise_day[index]))
        expected = txn_rate[index] * weekend * np.where(post, 1.8, 1.0)
        events = np.minimum(rng.poisson(expected), 4)
        event_days.append(np.repeat(active, events))
        event_accounts.append(np.full(int(events.sum()), index))

    day = np.concatenate(event_days)
    account_index = np.concatenate(event_accounts)
    total = day.size
    seconds = rng.integers(0, 86_400, total)
    timestamps = start + pd.to_timedelta(day.astype(np.int64) * 86_400 + seconds, unit="s")
    timestamp_us = epoch_micros(timestamps)

    home = home_country[account_index]
    is_compromised = compromised_account[account_index] & (
        timestamps >= compromise_at[account_index]
    )
    foreign_pool = np.array([[c for c in COUNTRIES if c != h] for h in home_country])
    foreign_choice = foreign_pool[account_index, rng.integers(0, len(COUNTRIES) - 1, total)]
    foreign_ip = rng.random(total) < np.where(is_compromised, 0.50, 0.07)
    foreign_shipping = rng.random(total) < np.where(is_compromised, 0.35, 0.10)
    ip_country = np.where(foreign_ip, foreign_choice, home)
    shipping_country = np.where(foreign_shipping, foreign_choice, home)

    category_names = list(MERCHANT_RISK)
    base_cdf = np.cumsum(_category_probabilities(False))
    comp_cdf = np.cumsum(_category_probabilities(True))
    category_draw = rng.random(total)
    category_index = np.where(
        is_compromised,
        np.searchsorted(comp_cdf, category_draw),
        np.searchsorted(base_cdf, category_draw),
    )
    category_index = np.clip(category_index, 0, len(category_names) - 1)
    merchant_category = np.asarray(category_names)[category_index]
    merchant_country = np.where(rng.random(total) < 0.22, foreign_choice, home)

    amount = base_amount[account_index] * rng.lognormal(0.0, 0.55, total)
    bumped = is_compromised & (rng.random(total) < 0.30)
    amount = np.where(bumped, amount * rng.uniform(2.5, 6.0, total), amount)
    amount = np.round(np.minimum(amount, 5_000.0), 2)

    avs = _three_way(
        rng.random(total), is_compromised, (0.22, 0.36), (0.04, 0.09), ("N", "U", "Y")
    )
    cvv = _three_way(
        rng.random(total), is_compromised, (0.18, 0.30), (0.02, 0.07), ("N", "U", "M")
    )
    failed_logins = np.where(
        is_compromised,
        rng.poisson(2.2, total),
        np.where(rng.random(total) < 0.03, rng.integers(1, 4, total), 0),
    )
    is_3ds = (rng.random(total) < np.where(is_compromised, 0.15, 0.38)).astype(int)
    promo_used = (rng.random(total) < np.where(is_compromised, 0.25, 0.16)).astype(int)
    channel_names = ("web", "ios", "android")
    base_channel = np.cumsum([0.50, 0.28, 0.22])
    comp_channel = np.cumsum([0.65, 0.20, 0.15])
    channel_draw = rng.random(total)
    channel_index = np.where(
        is_compromised,
        np.searchsorted(comp_channel, channel_draw),
        np.searchsorted(base_channel, channel_draw),
    )
    channel_index = np.clip(channel_index, 0, 2)
    channel = np.asarray(channel_names)[channel_index]
    email_age = np.asarray([DOMAINS[index][1] for index in domain_index], dtype=float)[
        account_index
    ]

    device_sequence = np.zeros(total, dtype=int)
    device_first_us = np.zeros(total, dtype=np.int64)
    order = np.lexsort((timestamp_us, account_index))
    ordered_accounts = account_index[order]
    start_position = 0
    while start_position < total:
        end_position = start_position + 1
        while (
            end_position < total
            and ordered_accounts[end_position] == ordered_accounts[start_position]
        ):
            end_position += 1
        account = int(ordered_accounts[start_position])
        first_seen = [int(signup_at[account].value // 1_000)]
        for position in order[start_position:end_position]:
            new_chance = 0.38 if is_compromised[position] else 0.03
            if rng.random() < new_chance:
                first_seen.append(int(timestamp_us[position]))
                device = len(first_seen) - 1
            else:
                device = int(rng.integers(0, len(first_seen)))
            device_sequence[position] = device
            device_first_us[position] = first_seen[device]
        start_position = end_position

    device_id = np.asarray(
        [
            f"{accounts[account]}-D{sequence + 1}"
            for account, sequence in zip(account_index, device_sequence, strict=True)
        ]
    )
    device_first_seen = pd.to_datetime(device_first_us, unit="us", utc=True)

    frame = pd.DataFrame(
        {
            "account_id": accounts[account_index],
            "timestamp": timestamps,
            "amount_usd": amount,
            "merchant_category": merchant_category,
            "merchant_country": merchant_country,
            "ip_country": ip_country,
            "device_id": device_id,
            "device_first_seen": device_first_seen,
            "account_country": home,
            "signup_at": signup_at[account_index],
            "billing_country": home,
            "shipping_country": shipping_country,
            "email_domain_age_days": email_age,
            "avs_result": avs,
            "cvv_result": cvv,
            "failed_logins_24h": failed_logins,
            "prior_chargebacks": prior_chargebacks[account_index],
            "promo_used": promo_used,
            "channel": channel,
            "is_3ds": is_3ds,
        }
    )
    frame = frame.sort_values(["timestamp", "account_id"], kind="mergesort").reset_index(drop=True)
    frame.insert(0, "txn_id", [f"T{index:08d}" for index in range(len(frame))])
    frame["is_fraud"] = _sample_labels(frame, config.target_fraud_rate, rng)
    return frame.loc[:, list(RAW_COLUMNS)]


def _sample_labels(frame: pd.DataFrame, target_rate: float, rng: np.random.Generator) -> np.ndarray:
    ordered = frame.sort_values(["account_id", "timestamp"], kind="mergesort")
    latent = rng.normal(0.0, 0.8, len(frame))
    timestamp_us = epoch_micros(ordered["timestamp"])
    device_first_us = epoch_micros(ordered["device_first_seen"])
    positions = ordered.index.to_numpy()
    accounts = ordered["account_id"].to_numpy()
    amount = ordered["amount_usd"].to_numpy(dtype=float)
    geo = (ordered["ip_country"].to_numpy() != ordered["account_country"].to_numpy()).astype(float)
    billing = (
        ordered["billing_country"].to_numpy() != ordered["shipping_country"].to_numpy()
    ).astype(float)
    avs = ordered["avs_result"].to_numpy()
    cvv = ordered["cvv_result"].to_numpy()
    failed = ordered["failed_logins_24h"].to_numpy(dtype=int)
    chargebacks = ordered["prior_chargebacks"].to_numpy(dtype=int)
    category_risk = np.asarray(
        [MERCHANT_RISK[str(value)] for value in ordered["merchant_category"]], dtype=float
    )
    three_ds = ordered["is_3ds"].to_numpy(dtype=int)
    web = (ordered["channel"].to_numpy() == "web").astype(float)

    start_position = 0
    while start_position < len(ordered):
        end_position = start_position + 1
        while end_position < len(ordered) and accounts[end_position] == accounts[start_position]:
            end_position += 1
        window: deque[int] = deque()
        history: list[float] = []
        for index in range(start_position, end_position):
            position = positions[index]
            now = int(timestamp_us[index])
            while window and window[0] <= now - HOUR_MICROS:
                window.popleft()
            velocity = len(window)
            median = float(np.median(history[-20:])) if history else float(amount[index])
            ratio = float(amount[index]) / max(median, 1.0)
            spike = float(np.clip(np.log(max(ratio, 0.05)), -2.0, 3.0))
            device_age = max(0.0, (now - int(device_first_us[index])) / DAY_MICROS)
            latent[position] += (
                -5.2
                + 2.8 * geo[index]
                + 1.2 * billing[index]
                + 2.0 * (device_age < 1.0)
                + 1.0 * max(spike, 0.0)
                + 0.55 * min(velocity, 5)
                + 0.45 * min(int(failed[index]), 3)
                + 0.55 * int(chargebacks[index])
                + 1.4 * (avs[index] == "N")
                + 0.5 * (avs[index] == "U")
                + 1.3 * (cvv[index] == "N")
                + 0.4 * (cvv[index] == "U")
                + 0.9 * category_risk[index]
                - 0.65 * int(three_ds[index])
                + 0.2 * web[index]
            )
            window.append(now)
            history.append(float(amount[index]))
        start_position = end_position

    low, high = -12.0, 12.0
    for _ in range(80):
        middle = (low + high) / 2.0
        mean_probability = float(np.mean(1.0 / (1.0 + np.exp(-(latent + middle)))))
        if mean_probability > target_rate:
            high = middle
        else:
            low = middle
    probabilities = 1.0 / (1.0 + np.exp(-(latent + (low + high) / 2.0)))
    return (rng.random(len(frame)) < probabilities).astype(int)


def write_dataset(frame: pd.DataFrame, path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    for column in ("timestamp", "device_first_seen", "signup_at"):
        out[column] = pd.to_datetime(out[column], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out.to_csv(target, index=False)
    return target


def load_transactions(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for column in ("timestamp", "device_first_seen", "signup_at"):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], utc=True)
    required = [column for column in RAW_COLUMNS if column not in frame.columns]
    if required:
        raise ValueError(f"missing required columns: {', '.join(required)}")
    return frame
