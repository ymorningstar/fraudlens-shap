"""Causal feature engineering for card-not-present transactions.

For every row, each aggregate is computed from strictly earlier events of the same
account. The windows are half-open: ``[timestamp - window, timestamp)``. A transaction
never contributes to its own velocity, amount history, or device/IP counts.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from .schema import (
    AVS_RISK,
    CHANNEL_CODE,
    CVV_RISK,
    FEATURES,
    MERCHANT_RISK,
    validate_raw,
)
from .timeutil import epoch_micros

HOUR = 3_600_000_000
DAY = 86_400_000_000


def build_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the feature matrix and aligned metadata (ids, timestamp, label)."""
    validate_raw(raw)
    frame = raw.copy()
    for column in ("timestamp", "device_first_seen", "signup_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    ordered = frame.sort_values(["account_id", "timestamp", "txn_id"], kind="mergesort")

    timestamp = epoch_micros(ordered["timestamp"])
    device_first = epoch_micros(ordered["device_first_seen"])
    signup = epoch_micros(ordered["signup_at"])
    amount = ordered["amount_usd"].to_numpy(dtype=float)
    devices = ordered["device_id"].to_numpy()
    ips = ordered["ip_country"].to_numpy()
    accounts = ordered["account_id"].to_numpy()
    geo = (ordered["ip_country"].to_numpy() != ordered["account_country"].to_numpy()).astype(
        float
    )
    billing = (
        ordered["billing_country"].to_numpy() != ordered["shipping_country"].to_numpy()
    ).astype(float)
    avs = ordered["avs_result"].to_numpy()
    cvv = ordered["cvv_result"].to_numpy()
    channel = ordered["channel"].to_numpy()
    category = ordered["merchant_category"].to_numpy()
    email_age = ordered["email_domain_age_days"].to_numpy(dtype=float)
    three_ds = ordered["is_3ds"].to_numpy(dtype=float)
    failed = ordered["failed_logins_24h"].to_numpy(dtype=float)
    chargebacks = ordered["prior_chargebacks"].to_numpy(dtype=float)
    promo = ordered["promo_used"].to_numpy(dtype=float)
    stamps = pd.to_datetime(timestamp, unit="us", utc=True)
    hours = stamps.hour.to_numpy()
    weekdays = stamps.day_of_week.to_numpy()

    matrix = np.zeros((len(ordered), len(FEATURES)), dtype=float)

    start_position = 0
    while start_position < len(ordered):
        end_position = start_position + 1
        while end_position < len(ordered) and accounts[end_position] == accounts[start_position]:
            end_position += 1

        hour_window: deque[int] = deque()
        day_window: deque[tuple[int, float]] = deque()
        week_window: deque[tuple[int, str, str]] = deque()
        day_sum = 0.0
        device_counts: dict[str, int] = {}
        ip_counts: dict[str, int] = {}
        history: list[float] = []
        total = 0.0
        total_square = 0.0

        for index in range(start_position, end_position):
            now = int(timestamp[index])
            while hour_window and hour_window[0] <= now - HOUR:
                hour_window.popleft()
            while day_window and day_window[0][0] <= now - DAY:
                _, expired = day_window.popleft()
                day_sum -= expired
            while week_window and week_window[0][0] <= now - 7 * DAY:
                _, device, ip = week_window.popleft()
                device_counts[device] -= 1
                if device_counts[device] == 0:
                    del device_counts[device]
                ip_counts[ip] -= 1
                if ip_counts[ip] == 0:
                    del ip_counts[ip]

            previous = len(history)
            if previous:
                mean = total / previous
                variance = max(total_square / previous - mean * mean, 0.0)
                deviation = variance**0.5
                z_score = 0.0 if deviation == 0 else float((amount[index] - mean) / deviation)
                z_score = float(np.clip(z_score, -5.0, 10.0))
                median = float(np.median(history[-20:]))
            else:
                z_score = 0.0
                median = float(amount[index])

            device_age = max(0.0, (now - int(device_first[index])) / DAY)
            account_age = max(0.0, (now - int(signup[index])) / DAY)

            row = (
                float(amount[index]),
                float(np.log1p(max(float(amount[index]), 0.0))),
                z_score,
                float(amount[index]) / max(median, 1.0),
                float(hours[index]),
                float(weekdays[index]),
                1.0 if weekdays[index] >= 5 else 0.0,
                account_age,
                float(len(hour_window)),
                float(len(day_window)),
                float(day_sum),
                float(len(device_counts)),
                float(len(ip_counts)),
                device_age,
                float(geo[index]),
                float(billing[index]),
                float(email_age[index]),
                float(three_ds[index]),
                AVS_RISK[str(avs[index])],
                CVV_RISK[str(cvv[index])],
                float(failed[index]),
                float(chargebacks[index]),
                float(promo[index]),
                CHANNEL_CODE[str(channel[index])],
                MERCHANT_RISK[str(category[index])],
                float(previous),
            )
            matrix[index, :] = row

            hour_window.append(now)
            day_window.append((now, float(amount[index])))
            day_sum += float(amount[index])
            device = str(devices[index])
            ip = str(ips[index])
            week_window.append((now, device, ip))
            device_counts[device] = device_counts.get(device, 0) + 1
            ip_counts[ip] = ip_counts.get(ip, 0) + 1
            history.append(float(amount[index]))
            total += float(amount[index])
            total_square += float(amount[index]) ** 2

        start_position = end_position

    features = pd.DataFrame(matrix, columns=list(FEATURES), index=ordered.index).sort_index()
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("feature matrix contains non-finite values")
    meta = ordered[["txn_id", "account_id", "timestamp", "is_fraud", "amount_usd"]].copy()
    meta = meta.sort_index()
    return features, meta


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    features, _ = build_features(frame)
    return features
