"""End-to-end: train a tiny model on fake data, register it, serve it, score."""
import importlib

import pytest
from fastapi.testclient import TestClient

from tests.test_core import fake_df


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    import fraud.config
    importlib.reload(fraud.config)
    import mlflow
    import xgboost as xgb

    from fraud.config import FEATURES, MODEL_ALIAS, MODEL_NAME
    from fraud.model import FraudModel, log_fraud_model

    df = fake_df(3000)
    df.loc[df["Class"] == 1, "V14"] -= 4  # make fraud learnable
    mlflow.set_tracking_uri(fraud.config.MLFLOW_URI)
    est = xgb.XGBClassifier(n_estimators=20, max_depth=3).fit(df[FEATURES], df["Class"])
    with mlflow.start_run():
        info = log_fraud_model(FraudModel(est, 0.5, FEATURES, "test"), df[FEATURES].head(2))
    mv = mlflow.register_model(info.model_uri, MODEL_NAME)
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, mv.version)

    import fraud.serve
    importlib.reload(fraud.serve)
    with TestClient(fraud.serve.app) as c:
        c.sample = df.iloc[0][["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]].to_dict()
        yield c, tmp_path


def test_health_reports_version_and_threshold(client):
    c, _ = client
    r = c.get("/health").json()
    assert r["status"] == "ok" and r["threshold"] == 0.5 and r["model_version"].endswith("v1")


def test_score_returns_decision_and_logs_request(client):
    c, tmp = client
    r = c.post("/score", json=c.sample)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["score"] <= 1 and body["flag"] == (body["score"] >= 0.5)
    assert (tmp / "requests.jsonl").read_text().count("\n") == 1


def test_rejects_bad_input(client):
    c, _ = client
    bad = dict(c.sample, Amount=-5)
    assert c.post("/score", json=bad).status_code == 422
