"""Central settings. Every number that changes a result lives here."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(os.getenv("FRAUD_DATA", ROOT / "data" / "creditcard.csv"))
REPORTS = ROOT / "reports"
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "fraud-detection")
MODEL_NAME = os.getenv("MODEL_NAME", "fraud-xgb")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

# Business target: catch at least this share of fraud.
TARGET_RECALL = float(os.getenv("TARGET_RECALL", "0.80"))

# Time-based split boundaries, as fractions of the sorted timeline.
# train | val (threshold + early stopping) | test (reported once) | future (drift + retrain replay)
SPLITS = {"train": 0.50, "val": 0.65, "test": 0.85}

SEED = 42
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount", "hour_of_day"]
LABEL = "Class"
