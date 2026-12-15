"""Temporal splits that never let the test window influence training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .timeutil import epoch_micros


@dataclass(frozen=True)
class TemporalSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    train_end_us: int
    validation_end_us: int
    counts: dict[str, dict[str, int]]

    def describe(self) -> dict[str, object]:
        return {
            "train_end": pd.Timestamp(self.train_end_us, unit="us", tz="UTC").isoformat(),
            "validation_end": pd.Timestamp(
                self.validation_end_us, unit="us", tz="UTC"
            ).isoformat(),
            "counts": self.counts,
        }


def temporal_split(
    meta: pd.DataFrame, train_fraction: float = 0.6, validation_fraction: float = 0.2
) -> TemporalSplit:
    if not 0.1 <= train_fraction < 0.95:
        raise ValueError("train_fraction must be in [0.1, 0.95)")
    if not 0.05 <= validation_fraction < 0.5:
        raise ValueError("validation_fraction must be in [0.05, 0.5)")
    if train_fraction + validation_fraction >= 0.98:
        raise ValueError("train and validation fractions leave no test window")

    timestamp = epoch_micros(pd.to_datetime(meta["timestamp"], utc=True))
    labels = meta["is_fraud"].to_numpy(dtype=int)
    train_cut = int(np.quantile(timestamp, train_fraction))
    validation_cut = int(np.quantile(timestamp, train_fraction + validation_fraction))
    train = timestamp < train_cut
    validation = (timestamp >= train_cut) & (timestamp < validation_cut)
    test = timestamp >= validation_cut
    masks = {"train": train, "validation": validation, "test": test}
    counts = {
        name: {"rows": int(mask.sum()), "fraud": int(labels[mask].sum())}
        for name, mask in masks.items()
    }
    for name, count in counts.items():
        if count["rows"] == 0:
            raise ValueError(f"{name} split is empty; provide more transactions")
    return TemporalSplit(train, validation, test, train_cut, validation_cut, counts)
