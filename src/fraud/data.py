"""Load the ULB credit card dataset and split it by time, never at random."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .config import DATA_PATH, LABEL, SPLITS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same function in training and serving, so features can't drift apart."""
    out = df.copy()
    # Time = seconds since the first transaction in the dump; hour of day is the
    # only part of it that generalises to new data.
    out["hour_of_day"] = (out["Time"] // 3600) % 24
    return out


def load(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return add_features(df.sort_values("Time", kind="stable").reset_index(drop=True))


def data_version(path=DATA_PATH) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def time_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Cut the timeline into contiguous blocks. Assumes df is sorted by Time."""
    n = len(df)
    a, b, c = (int(n * SPLITS[k]) for k in ("train", "val", "test"))
    parts = {
        "train": df.iloc[:a],
        "val": df.iloc[a:b],
        "test": df.iloc[b:c],
        "future": df.iloc[c:],
    }
    # Guard: every later block starts at or after the previous one ends.
    keys = list(parts)
    for k1, k2 in zip(keys, keys[1:], strict=False):
        assert parts[k1]["Time"].max() <= parts[k2]["Time"].min(), f"{k1} overlaps {k2}"
    return parts


def describe(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for k, d in parts.items():
        rows.append({
            "split": k,
            "rows": len(d),
            "frauds": int(d[LABEL].sum()),
            "fraud_rate_%": round(100 * d[LABEL].mean(), 3),
            "hours": f"{d['Time'].min() / 3600:.1f}-{d['Time'].max() / 3600:.1f}",
        })
    return pd.DataFrame(rows)


def xy(d: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    return d[features], d[LABEL].to_numpy()
