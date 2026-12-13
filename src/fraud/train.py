"""Train baseline + XGBoost variants, pick on validation, report once on test.

Usage: python -m fraud.train
Writes reports/train_results.json and reports/results_table.md, logs every run to MLflow,
and registers the winner as `fraud-xgb@champion`.
"""
from __future__ import annotations

import json
import subprocess
import time

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import EXPERIMENT, FEATURES, MLFLOW_URI, MODEL_ALIAS, MODEL_NAME, REPORTS, SEED, TARGET_RECALL
from .data import data_version, describe, load, time_split, xy
from .metrics import at_threshold, threshold_for_recall
from .model import FraudModel, log_fraud_model


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "nogit"


def undersample(X: pd.DataFrame, y: np.ndarray, ratio: int, seed=SEED):
    """Keep every fraud, keep `ratio` normal rows per fraud."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    keep = np.concatenate([pos, rng.choice(neg, size=min(len(neg), ratio * len(pos)), replace=False)])
    keep.sort()
    return X.iloc[keep], y[keep]


def xgb_model(spw: float, **kw):
    params = dict(n_estimators=1000, max_depth=5, learning_rate=0.05, subsample=0.9,
                  colsample_bytree=0.8, eval_metric="aucpr", early_stopping_rounds=50,
                  tree_method="hist", n_jobs=2, random_state=SEED, scale_pos_weight=spw)
    params.update(kw)
    return xgb.XGBClassifier(**params)


def bootstrap_ci(y, s, thr, n=1000, seed=SEED):
    """95% CI for test precision and PR-AUC. The test set has few frauds, so say so."""
    rng = np.random.default_rng(seed)
    prec, auc = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        m = at_threshold(y[i], s[i], thr)
        prec.append(m["precision"])
        auc.append(m["pr_auc"])

    def q(a):
        return [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]

    return {"precision_95ci": q(prec), "pr_auc_95ci": q(auc)}


def candidates(Xtr, ytr, Xva, yva):
    neg, pos = (ytr == 0).sum(), (ytr == 1).sum()
    spw = neg / pos

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    yield "logreg_balanced", lr, {"class_weight": "balanced"}, lambda m: m.fit(Xtr, ytr)

    m = xgb_model(spw)
    yield "xgb_scale_pos_weight", m, {"scale_pos_weight": round(spw, 1)}, \
        lambda m: m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

    m = xgb_model(1.0)
    yield "xgb_unweighted", m, {"scale_pos_weight": 1.0}, \
        lambda m: m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

    Xu, yu = undersample(Xtr, ytr, ratio=50)
    m = xgb_model(1.0)
    yield "xgb_undersample_1to50", m, {"undersample_ratio": 50}, \
        lambda m: m.fit(Xu, yu, eval_set=[(Xva, yva)], verbose=False)


def main():
    REPORTS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    df = load()
    parts = time_split(df)
    print(describe(parts).to_string(index=False))
    Xtr, ytr = xy(parts["train"], FEATURES)
    Xva, yva = xy(parts["val"], FEATURES)
    Xte, yte = xy(parts["test"], FEATURES)
    dv, sha = data_version(), git_sha()

    results = []
    for name, model, extra, fit in candidates(Xtr, ytr, Xva, yva):
        with mlflow.start_run(run_name=name) as run:
            t0 = time.time()
            fit(model)
            train_s = time.time() - t0
            s_va = model.predict_proba(Xva)[:, 1]
            thr = threshold_for_recall(yva, s_va, TARGET_RECALL)
            val = at_threshold(yva, s_va, thr)
            s_te = model.predict_proba(Xte)[:, 1]
            test = at_threshold(yte, s_te, thr)  # threshold from val, applied unchanged
            ci = bootstrap_ci(yte, s_te, thr)

            mlflow.log_params({"model": name, "target_recall": TARGET_RECALL, "data_version": dv,
                               "git_sha": sha, "features": len(FEATURES), **extra})
            if hasattr(model, "best_iteration"):
                mlflow.log_param("best_iteration", model.best_iteration)
            mlflow.log_metrics({"threshold": thr, "train_seconds": train_s,
                                **{f"val_{k}": v for k, v in val.items()},
                                **{f"test_{k}": v for k, v in test.items()}})
            fm = FraudModel(model, thr, FEATURES, name)
            info = log_fraud_model(fm, Xva.head(3))
            results.append({"name": name, "run_id": run.info.run_id, "model_uri": info.model_uri,
                            "threshold": thr, "val": val, "test": test, "test_ci": ci,
                            "train_seconds": round(train_s, 1)})
            print(f"{name:24s} val PR-AUC {val['pr_auc']:.3f}  val prec@{TARGET_RECALL:.0%}rec "
                  f"{val['precision']:.3f} | test prec {test['precision']:.3f} rec {test['recall']:.3f}")

    # Model selection uses validation only.
    best = max(results, key=lambda r: (r["val"]["pr_auc"], r["val"]["precision"]))
    client = MlflowClient()
    mv = mlflow.register_model(best["model_uri"], MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, mv.version)
    client.set_model_version_tag(MODEL_NAME, mv.version, "threshold", str(best["threshold"]))
    client.set_model_version_tag(MODEL_NAME, mv.version, "data_version", dv)
    print(f"\nregistered {MODEL_NAME} v{mv.version} as @{MODEL_ALIAS}: {best['name']}")

    out = {"data_version": dv, "git_sha": sha, "target_recall": TARGET_RECALL,
           "splits": describe(parts).to_dict(orient="records"),
           "champion": {"name": best["name"], "version": mv.version}, "runs": results}
    (REPORTS / "train_results.json").write_text(json.dumps(out, indent=2))
    write_table(out)


def write_table(out):
    lines = ["| model | val PR-AUC | test PR-AUC | test precision @ val threshold | test recall "
             "| frauds caught / 10k | good customers flagged / 10k |",
             "|---|---|---|---|---|---|---|"]
    for r in out["runs"]:
        t, ci = r["test"], r["test_ci"]
        star = " **(champion)**" if r["name"] == out["champion"]["name"] else ""
        lines.append(f"| {r['name']}{star} | {r['val']['pr_auc']:.3f} | {t['pr_auc']:.3f} "
                     f"{ci['pr_auc_95ci']} | {t['precision']:.3f} {ci['precision_95ci']} | "
                     f"{t['recall']:.3f} ({t['tp']}/{t['tp'] + t['fn']}) | "
                     f"{t['frauds_caught_per_10k']:.2f} | {t['good_customers_flagged_per_10k']:.2f} |")
    (REPORTS / "results_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
