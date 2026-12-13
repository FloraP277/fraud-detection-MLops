"""Challenger vs champion.

Rule (docs/decisions.md): retrain only when drift fired AND newer labelled data exists.
The challenger is the champion's recipe trained on all labelled data up to now
(train + val), with its threshold set on the most recent labelled window (test).
Both models are then scored on the same newest window (future) and the challenger is
promoted only if it wins on PR-AUC without losing recall.

    python -m fraud.retrain --drift-report reports/drift_future_behaviour.json
"""
from __future__ import annotations

import argparse
import json

import mlflow
import pandas as pd
from mlflow import MlflowClient

from .config import EXPERIMENT, FEATURES, MLFLOW_URI, MODEL_ALIAS, MODEL_NAME, REPORTS, TARGET_RECALL
from .data import data_version, load, time_split, xy
from .metrics import at_threshold, threshold_for_recall
from .model import FraudModel, load_fraud_model, log_fraud_model
from .train import git_sha, undersample, xgb_model


def decide(champ: dict, chall: dict, min_gain: float = 0.005) -> tuple[bool, str]:
    if chall["recall"] + 1e-9 < champ["recall"]:
        return False, "challenger catches less fraud on recent data"
    if chall["pr_auc"] < champ["pr_auc"] + min_gain:
        return False, f"challenger PR-AUC gain < {min_gain}"
    return True, "challenger wins on PR-AUC without losing recall"


def main(drift_report: str | None, force: bool):
    if drift_report and not force:
        v = json.loads(open(drift_report).read())
        if not v["dataset_drift"]:
            print("no drift: keeping champion, nothing to do")
            return

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    champ_mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    champion, _ = load_fraud_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")

    parts = time_split(load())
    labelled = pd.concat([parts["train"], parts["val"]])
    Xl, yl = xy(labelled, FEATURES)
    Xr, yr = xy(parts["test"], FEATURES)      # most recent labelled window
    Xf, yf = xy(parts["future"], FEATURES)    # newest window: the comparison set

    Xu, yu = undersample(Xl, yl, ratio=50)
    est = xgb_model(1.0)
    est.fit(Xu, yu, eval_set=[(Xr, yr)], verbose=False)
    thr = threshold_for_recall(yr, est.predict_proba(Xr)[:, 1], TARGET_RECALL)
    challenger = FraudModel(est, thr, FEATURES, "xgb_undersample_1to50_retrained")

    champ_m = at_threshold(yf, champion.score(Xf), champion.threshold)
    chall_m = at_threshold(yf, challenger.score(Xf), challenger.threshold)
    promote, why = decide(champ_m, chall_m)

    with mlflow.start_run(run_name="challenger"):
        mlflow.log_params({"model": challenger.kind, "trained_on": "train+val",
                           "threshold_set_on": "test", "compared_on": "future",
                           "data_version": data_version(), "git_sha": git_sha(),
                           "champion_version": champ_mv.version})
        mlflow.log_metrics({"threshold": thr,
                            **{f"future_{k}": v for k, v in chall_m.items()},
                            **{f"champion_future_{k}": v for k, v in champ_m.items()}})
        info = log_fraud_model(challenger, Xr.head(3))

    mv = mlflow.register_model(info.model_uri, MODEL_NAME)
    client.set_model_version_tag(MODEL_NAME, mv.version, "threshold", str(thr))
    client.set_model_version_tag(MODEL_NAME, mv.version, "role", "challenger")
    if promote:
        client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, mv.version)
    client.set_model_version_tag(MODEL_NAME, mv.version, "decision", why)

    out = {"champion_version": champ_mv.version, "challenger_version": mv.version,
           "compared_on": f"future window ({len(yf)} tx, {int(yf.sum())} frauds)",
           "champion": champ_m, "challenger": chall_m, "promoted": promote, "reason": why}
    (REPORTS / "retrain_decision.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("compared_on", "promoted", "reason")}, indent=2))
    for name, m in (("champion", champ_m), ("challenger", chall_m)):
        print(f"{name:10s} PR-AUC {m['pr_auc']:.3f} precision {m['precision']:.3f} "
              f"recall {m['recall']:.3f} ({m['tp']}/{m['tp'] + m['fn']}) fp {m['fp']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drift-report", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(a.drift_report, a.force)
