"""The deployable unit: model + threshold + feature list, logged to MLflow together.

A model without its threshold isn't deployable, so they are never stored apart.
"""
from __future__ import annotations

import mlflow.pyfunc
import numpy as np
import pandas as pd


class FraudModel(mlflow.pyfunc.PythonModel):
    def __init__(self, estimator, threshold: float, features: list[str], kind: str):
        self.estimator = estimator
        self.threshold = float(threshold)
        self.features = list(features)
        self.kind = kind

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X[self.features])[:, 1]

    def predict(self, context, model_input: pd.DataFrame, params=None):  # pyfunc API
        s = self.score(model_input)
        return pd.DataFrame({"score": s, "flag": s >= self.threshold})


def log_fraud_model(model: FraudModel, input_example: pd.DataFrame):
    return mlflow.pyfunc.log_model(
        name="model",
        python_model=model,
        input_example=input_example,
        pip_requirements=["xgboost", "scikit-learn", "pandas", "mlflow"],
    )


def load_fraud_model(uri: str) -> tuple[FraudModel, str]:
    """Returns the unwrapped model and the resolved version string."""
    pyfunc = mlflow.pyfunc.load_model(uri)
    version = pyfunc.metadata.run_id or "unknown"
    return pyfunc.unwrap_python_model(), version
