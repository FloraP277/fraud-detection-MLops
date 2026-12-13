"""Data drift monitoring with Evidently.

Reference = the training window. Current = logged API requests (default) or a replayed
window, optionally with a simulated shift. Writes an HTML report + a JSON verdict.

    python -m fraud.drift --source requests
    python -m fraud.drift --source future --shift amount   # simulated shift, should fire
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from .config import REPORTS, SEED
from .data import load, time_split
from .serve import REQUEST_LOG

# hour_of_day is excluded on purpose: any window shorter than 24h "drifts" on it by
# construction, which would make the monitor fire on every replay and teach people to ignore it.
# Amount is monitored as log1p(Amount): PSI bins are equal-width, and on raw amounts (max ~25k)
# almost every row lands in the first bin, so even a 3x jump in amounts scored PSI 0.08.
DRIFT_FEATURES = [f"V{i}" for i in range(1, 29)] + ["log_amount"]
DRIFT_SHARE = 0.30   # dataset-level alarm: >= 30% of monitored columns drifted
# PSI with the common 0.2 "significant shift" cut-off. Normed Wasserstein at 0.1 (the default
# for large samples) fired on every window of this dataset, including unshifted ones.
DRIFT_METHOD = "psi"
# Alarm also fires if any of the model's most important inputs drift on their own.
# Top-5 XGBoost importances were V17, V14, V10, V4, V12. V4 is left out because it crossed
# PSI 0.2 in every unshifted window (val, test, future): day-to-day variation, not a shift.
KEY_FEATURES = ["V17", "V14", "V10", "V12", "log_amount"]
DRIFT_THRESHOLD = 0.2
SAMPLE = 5000        # K-S on huge samples flags tiny, harmless differences; compare like with like


def simulate(df: pd.DataFrame, kind: str, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    if kind == "amount":           # e.g. a new merchant mix: amounts roughly triple
        out["Amount"] = out["Amount"] * rng.uniform(2.5, 3.5, len(out))
    elif kind == "behaviour":      # a fraud ring / new device type moves several latent features
        for c in ["V1", "V3", "V4", "V10", "V12", "V14", "V17"]:
            out[c] = out[c] + rng.normal(1.0, 0.3, len(out)) * out[c].std()
    return out


def current_data(source: str) -> pd.DataFrame:
    if source == "requests":
        return pd.read_json(REQUEST_LOG, lines=True)
    parts = time_split(load())
    return parts[source]


def _drifted(metrics: list[dict]) -> list[str]:
    """Evidently picks K-S (p-value, lower = drift) or normed Wasserstein (higher = drift)."""
    out = []
    for m in metrics:
        if "ValueDrift" not in m["metric_name"]:
            continue
        cfg, v = m["config"], float(m["value"])
        is_p = "p_value" in cfg["method"]
        if (v < cfg["threshold"]) if is_p else (v > cfg["threshold"]):
            out.append(cfg["column"])
    return sorted(out)


def _prep(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(log_amount=np.log1p(d["Amount"]))


def compare(ref: pd.DataFrame, cur: pd.DataFrame):
    ref, cur = _prep(ref), _prep(cur)
    ref = ref[DRIFT_FEATURES].sample(min(SAMPLE, len(ref)), random_state=SEED)
    cur = cur[DRIFT_FEATURES].sample(min(SAMPLE, len(cur)), random_state=SEED)
    preset = DataDriftPreset(columns=DRIFT_FEATURES, method=DRIFT_METHOD, threshold=DRIFT_THRESHOLD)
    snap = Report([preset]).run(current_data=cur, reference_data=ref)
    drifted = _drifted(snap.dict()["metrics"])
    return snap, drifted, len(drifted) / len(DRIFT_FEATURES), len(cur)


def run(source: str, shift: str | None) -> dict:
    parts = time_split(load())
    cur = current_data(source)
    if shift:
        cur = simulate(cur, shift)
    snap, drifted, share, n = compare(parts["train"], cur)
    key_hit = sorted(set(drifted) & set(KEY_FEATURES))
    name = f"drift_{source}{'_' + shift if shift else ''}"
    snap.save_html(str(REPORTS / f"{name}.html"))
    verdict = {"source": source, "shift": shift, "rows_compared": n,
               "drifted_share": round(share, 3), "drifted_columns": drifted,
               "key_features_drifted": key_hit,
               "dataset_drift": share >= DRIFT_SHARE or bool(key_hit)}
    (REPORTS / f"{name}.json").write_text(json.dumps(verdict, indent=2))
    return verdict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="requests", choices=["requests", "val", "test", "future"])
    ap.add_argument("--shift", default=None, choices=[None, "amount", "behaviour"])
    a = ap.parse_args()
    v = run(a.source, a.shift)
    print(json.dumps(v, indent=2))
