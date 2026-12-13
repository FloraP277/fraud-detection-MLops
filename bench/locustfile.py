"""Load test for POST /score.

Replays real transactions from the held-out test window so payloads look like production.
    locust -f bench/locustfile.py --host http://localhost:8000 --headless -u 20 -r 20 -t 60s
"""
import random

import pandas as pd
from locust import HttpUser, between, task

from fraud.config import DATA_PATH

_cols = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
_rows = pd.read_csv(DATA_PATH, usecols=_cols).sample(5000, random_state=0).to_dict(orient="records")


class Scorer(HttpUser):
    wait_time = between(0, 0)  # closed loop: each user fires as fast as responses come back

    @task
    def score(self):
        self.client.post("/score", json=random.choice(_rows))
