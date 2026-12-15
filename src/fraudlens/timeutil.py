"""Timezone-safe conversion of pandas datetimes to integer microseconds."""

from __future__ import annotations

import numpy as np
import pandas as pd


def epoch_micros(values: pd.Series | pd.Index | pd.DatetimeIndex) -> np.ndarray:
    array = values.array if isinstance(values, (pd.Series, pd.Index)) else values
    integers = np.asarray(array.asi8, dtype=np.int64)
    unit = getattr(array, "unit", "ns")
    if unit == "us":
        return integers
    if unit == "ns":
        return integers // 1_000
    if unit == "ms":
        return integers * 1_000
    if unit == "s":
        return integers * 1_000_000
    raise ValueError(f"unsupported datetime unit: {unit}")
