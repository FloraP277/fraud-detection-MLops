"""FastAPI scoring service.

The model and its threshold are loaded ONCE at startup from the MLflow registry alias,
so promoting a new champion never needs a code change, only a restart (or POST /reload).
Every request is logged (features, score, model version) for drift monitoring.
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import MLFLOW_URI, MODEL_ALIAS, MODEL_NAME, ROOT
from .model import FraudModel, load_fraud_model

REQUEST_LOG = Path(os.getenv("REQUEST_LOG", ROOT / "logs" / "requests.jsonl"))
STATE: dict = {}
_log_lock = threading.Lock()


class Transaction(BaseModel):
    """Raw transaction as it arrives. `Time` is seconds since the stream started."""
    Time: float = Field(ge=0)
    Amount: float = Field(ge=0)
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float

    def to_frame(self) -> pd.DataFrame:
        from .data import add_features  # same feature code as training
        return add_features(pd.DataFrame([self.model_dump()]))


class ScoreOut(BaseModel):
    score: float
    flag: bool
    threshold: float
    model_version: str


def load_champion():
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    model, _ = load_fraud_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    STATE.update(model=model, version=f"{MODEL_NAME}:v{mv.version}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_champion()
    REQUEST_LOG.parent.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="Fraud scoring API", version="1.0", lifespan=lifespan)


def log_request(feats: pd.DataFrame, score: float, version: str):
    rec = feats.iloc[0].to_dict() | {"score": score, "model_version": version, "ts": time.time()}
    with _log_lock, open(REQUEST_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


@app.post("/score", response_model=ScoreOut)
def score(tx: Transaction) -> ScoreOut:
    model: FraudModel = STATE["model"]
    feats = tx.to_frame()
    p = float(model.score(feats)[0])
    log_request(feats, p, STATE["version"])
    return ScoreOut(score=p, flag=p >= model.threshold, threshold=model.threshold,
                    model_version=STATE["version"])


@app.get("/health")
def health():
    if "model" not in STATE:
        raise HTTPException(503, "model not loaded")
    return {"status": "ok", "model_version": STATE["version"], "threshold": STATE["model"].threshold}


@app.post("/reload")
def reload():
    """Pick up a newly promoted champion without restarting the container."""
    load_champion()
    return health()
