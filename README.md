# Fraud detection model in production

XGBoost fraud scoring on 284,807 real card transactions, with a **time-based split**, a threshold tuned to a business recall target, an **MLflow** model registry, a **FastAPI** scoring service, **Evidently** drift monitoring, and a challenger-vs-champion retraining flow.

![CI](https://github.com/FloraP277/fraud-detection-mlops/actions/workflows/ci.yml/badge.svg)

## The problem

A payments company scores every card transaction before approving it. Fraud here is **0.17%** of traffic (492 of 284,807), so a model that always says "not fraud" is 99.8% accurate and catches nothing. Every missed fraud is lost money, and every blocked good customer is a support call. The business target is to **catch at least 80% of fraud** while flagging as few good customers as possible, fast enough to sit inside checkout.

## Results

All numbers below come from `make all` on the public ULB dataset, and every run is logged in MLflow. The threshold is chosen on the validation window and then applied **unchanged** to the later, untouched test window. Brackets give 95% bootstrap intervals, because the test window holds only 72 frauds.

| model | val PR-AUC | test PR-AUC | test precision | test recall | frauds caught / 10k tx | good customers flagged / 10k tx |
|---|---|---|---|---|---|---|
| logistic regression (balanced), baseline | 0.845 | 0.770 [0.67, 0.86] | 0.953 [0.89, 1.00] | 0.569 (41/72) | 7.20 | 0.35 |
| XGBoost, `scale_pos_weight` | 0.811 | 0.772 [0.67, 0.86] | 0.857 [0.76, 0.94] | 0.750 (54/72) | 9.48 | 1.58 |
| XGBoost, unweighted | 0.836 | 0.795 [0.70, 0.88] | 0.794 [0.70, 0.89] | 0.750 (54/72) | 9.48 | 2.46 |
| **XGBoost, undersample 1:50 (champion)** | **0.855** | 0.774 [0.67, 0.87] | **0.844** [0.75, 0.93] | **0.750** (54/72) | 9.48 | 1.76 |

![precision-recall curve](reports/pr_curve.png)

**What the table says.**
- XGBoost catches **13 more frauds** than the logistic-regression baseline on the same test window (54 vs 41 of 72). It pays for that with about 1.4 extra good customers flagged per 10,000 transactions.
- The champion was picked on **validation PR-AUC only**. On test, the unweighted XGBoost scored a slightly higher PR-AUC, but the confidence intervals overlap almost completely. Picking a model on test would be leakage.
- **The 80% recall target did not hold on test.** The threshold reached 82% recall on validation but only 75% on test. Section 5 below explains why: the feature distributions move over the two days. Forcing 80% recall on test would have taken a threshold of 0.085, and precision would have fallen to **0.46**, with 68 good customers flagged instead of 10. That trade-off is the business's call, so it is written up here instead of being hidden by tuning on test.

### Serving latency

FastAPI with one uvicorn worker. The model and threshold load once at startup. Locust runs closed-loop on the **same 2-vCPU machine** (Intel Xeon 2.3 GHz, no GPU), so the load generator competes with the API for CPU.

| concurrent users | req/s | p50 ms | p95 ms | p99 ms | failures |
|---|---|---|---|---|---|
| 1 | 229 | 4 | **5** | 7 | 0 / 6,865 |
| 5 | 170 | 29 | 43 | 51 | 0 / 5,096 |
| 10 | 158 | 62 | 89 | 100 | 0 / 4,750 |
| 20 | 153 | 130 | 170 | 190 | 0 / 4,607 |

A single request takes 5 ms at p95, well under the 50 ms target. Throughput levels off at about 155 req/s on one worker, so latency above 5 users is queueing time, not model time. To serve more load, scale out with more workers or replicas. It does not need a faster model.

### Drift monitoring

Reference data is the training window. Each feature is compared with PSI, and a column counts as drifted above 0.2. An alarm fires when at least 30% of columns drift **or** any key model input drifts (V17, V14, V10, V12, log amount).

| current data | drifted columns | key features drifted | alarm |
|---|---|---|---|
| logged API requests (load-test replay) | 3% | none | no |
| validation window, unshifted | 24% | V12 | **yes (false alarm)** |
| test window, unshifted | 21% | none | no |
| future window, unshifted | 24% | none | no |
| future window, amounts ×2.5–3.5 (simulated) | 28% | log amount | **yes** |
| future window, 7 behaviour features shifted (simulated) | 38% | V10, V12, V14, V17 | **yes** |

The monitor caught both simulated shifts. It also raised one false alarm out of four unshifted windows. The full report for the behaviour shift is in [`reports/drift_future_behaviour.html`](reports/drift_future_behaviour.html).

### Challenger vs champion

The retrain rule only acts when the drift report fires. The challenger uses the champion's recipe trained on all labelled data so far, with its threshold set on the newest labelled window. Both models are then scored on the same newest window (the last 6 hours, 52 frauds). The challenger is promoted only if it wins on PR-AUC **without losing recall**.

| model | PR-AUC | precision | recall | good customers flagged |
|---|---|---|---|---|
| champion (v1) | 0.740 | 0.860 | 0.712 (37/52) | 6 |
| challenger (v2) | 0.760 | 0.736 | 0.750 (39/52) | 14 |

The rule promoted v2, and the API picks it up through the `@champion` alias (`POST /reload`) with no code change. One caveat: the drift that *triggered* this retrain was simulated, but the comparison ran on real, unshifted transactions.

## What I built

```mermaid
flowchart LR
  A[creditcard.csv<br/>284,807 tx] --> B[time split<br/>train / val / test / future]
  B --> C[train.py<br/>LogReg + 3 XGBoost variants]
  C --> D[(MLflow<br/>runs + registry)]
  D -- "@champion alias" --> E[FastAPI /score]
  E --> F[logs/requests.jsonl]
  F --> G[drift.py<br/>Evidently PSI]
  G -- drift --> H[retrain.py<br/>challenger vs champion]
  H -- wins --> D
```

- **`data.py`** sorts by `Time` and cuts the timeline into four contiguous blocks: train (hours 0–23.5), val (23.5–35), test (35–42) and future (42–48). An assertion checks that the blocks never overlap. The same `add_features` function is used in training and serving.
- **`train.py`** trains a logistic-regression baseline and three XGBoost imbalance strategies. It picks the threshold on val as the highest one that still reaches 80% recall, reports test results once, and logs params, metrics, data hash and git SHA to MLflow. The winner is registered as `fraud-xgb@champion`.
- **`model.py`** bundles the model, its threshold and its feature list into one MLflow pyfunc. A model without its threshold isn't deployable, so the two are never stored apart.
- **`serve.py`** loads the champion once at startup, validates input with Pydantic, returns `score`, `flag`, `threshold` and `model_version`, and logs every request for drift monitoring.
- **`drift.py`** and **`retrain.py`** run the monitoring and the promote-or-keep loop described above.

## Decisions and trade-offs

The full write-up is in [docs/decisions.md](docs/decisions.md).
- **Time split over random split.** A random split leaks future patterns into training. Here it would also hide the drift that made the 80% target slip on test.
- **Undersampling over `scale_pos_weight`.** It won on validation PR-AUC and trains on about 14k rows instead of 142k. It gives up 0.2 good-customer flags per 10k against the `scale_pos_weight` model on test.
- **Keeping the val threshold even though it missed 80% on test.** Re-tuning on test would make the test number meaningless. The real fix is retraining on recent data, which the retrain flow does.
- **PSI on log(amount) and a key-feature rule instead of Evidently's defaults.** The default normed-Wasserstein test flagged 76% of columns on every unshifted window, which would train people to ignore it. Raw-amount PSI scored a 3× jump at only 0.08.

## What didn't work

- The default drift settings alarmed on **every** window, shifted or not. I replaced them, as explained above.
- Matching the drift reference to the same hours of day (the features follow a daily cycle) did not reduce false alarms here, so I removed it.
- The 80% recall target was missed on test (75%). This is reported rather than tuned away.

## Run it

```bash
git clone https://github.com/FloraP277/fraud-detection-mlops && cd fraud-detection-mlops
pip install -r requirements-dev.txt
make data       # downloads the dataset (Kaggle CLI, or a public mirror) and checks the row and fraud counts
make train      # trains everything, registers the champion, writes reports/
make serve      # API on :8000, docs at /docs
make load       # in a second terminal: Locust at 1/5/10/20 users -> reports/load/summary.md
make drift retrain
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs and the registry
```

With Docker: `docker compose --profile train run --rm trainer`, then `docker compose up api mlflow`. The compose file is written but untested, because I built this without a Docker daemon.

Example request:
```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d '{"Time": 150000, "Amount": 12.5, "V1": -1.2, ..., "V28": 0.03}'
# {"score":0.0031,"flag":false,"threshold":0.317,"model_version":"fraud-xgb:v1"}
```

CI runs lint and 11 tests on every push. On pushes it also retrains on the real dataset and fails if the champion's test PR-AUC drops below 0.70 or its recall below 0.70.

## What's next

- SHAP explanations on every flag, so a fraud analyst can see why a transaction was blocked.
- Shadow deployment: run the challenger on live traffic without acting on it before promoting it.

## Data and credits

The dataset is [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by the Machine Learning Group, ULB, and Worldline (Dal Pozzolo et al., 2015), released under the Open Database License. It is not committed to this repo. Download it with `make data`.
