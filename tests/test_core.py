import numpy as np
import pandas as pd
import pytest

from fraud.data import add_features, time_split
from fraud.drift import _drifted
from fraud.metrics import at_threshold, threshold_for_recall
from fraud.retrain import decide


def fake_df(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f"V{i}": rng.normal(size=n) for i in range(1, 29)})
    df["Time"] = np.sort(rng.uniform(0, 172_800, n))
    df["Amount"] = rng.exponential(80, n)
    df["Class"] = (rng.uniform(size=n) < 0.02).astype(int)
    return add_features(df)


def test_time_split_is_ordered_and_complete():
    df = fake_df()
    parts = time_split(df)
    assert sum(len(p) for p in parts.values()) == len(df)
    order = ["train", "val", "test", "future"]
    for a, b in zip(order, order[1:], strict=False):
        assert parts[a]["Time"].max() <= parts[b]["Time"].min()


def test_hour_of_day_wraps():
    df = add_features(pd.DataFrame({"Time": [0, 3600 * 25, 3600 * 47.5]}))
    assert df["hour_of_day"].tolist() == [0, 1, 23]


def test_threshold_hits_target_recall():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=5000) < 0.05).astype(int)
    s = np.clip(y * 0.4 + rng.uniform(size=5000) * 0.7, 0, 1)
    thr = threshold_for_recall(y, s, 0.8)
    assert at_threshold(y, s, thr)["recall"] >= 0.8


def test_at_threshold_counts():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.1])
    m = at_threshold(y, s, 0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


@pytest.mark.parametrize("champ,chall,expected", [
    ({"recall": 0.8, "pr_auc": 0.70}, {"recall": 0.8, "pr_auc": 0.75}, True),
    ({"recall": 0.8, "pr_auc": 0.70}, {"recall": 0.7, "pr_auc": 0.90}, False),  # loses recall
    ({"recall": 0.8, "pr_auc": 0.70}, {"recall": 0.8, "pr_auc": 0.702}, False),  # gain too small
])
def test_promotion_rule(champ, chall, expected):
    assert decide(champ, chall)[0] is expected


def test_drift_parser_handles_both_directions():
    metrics = [
        {"metric_name": "ValueDrift(a)", "config": {"column": "a", "method": "psi", "threshold": 0.2}, "value": 0.5},
        {"metric_name": "ValueDrift(b)", "config": {"column": "b", "method": "psi", "threshold": 0.2}, "value": 0.1},
        {"metric_name": "ValueDrift(c)", "config": {"column": "c", "method": "K-S p_value", "threshold": 0.05}, "value": 0.01},
        {"metric_name": "ValueDrift(d)", "config": {"column": "d", "method": "K-S p_value", "threshold": 0.05}, "value": 0.9},
    ]
    assert _drifted(metrics) == ["a", "c"]
