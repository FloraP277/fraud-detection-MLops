# Decisions and trade-offs

## 1. Split by time, four blocks
`train` (hours 0–23.5), `val` (23.5–35.1), `test` (35.1–42.0), `future` (42.0–48.0).
`val` is used for early stopping, model selection and the threshold. `test` is reported once. `future` stands in for "production after deployment" in the drift and retrain demos.
**Cost:** the test window has only 72 frauds, so every test metric comes with a bootstrap interval. The intervals are wide, about ±0.1 on precision.

## 2. Metric: precision at a fixed recall, plus PR-AUC
Accuracy is meaningless at a 0.17% base rate. The business sets the recall target (80%), and the model's job is to minimise false flags at that recall. Results are also reported as frauds caught and good customers flagged per 10,000 transactions, because that is how the business reads them.

## 3. Imbalance: undersampling 1:50 won on validation
| strategy | val PR-AUC |
|---|---|
| `scale_pos_weight` (≈529) | 0.811 |
| unweighted | 0.836 |
| undersample 1 fraud : 50 normal | **0.855** |

Undersampling also trains about 4× faster (0.4 s vs 1.8 s). **Cost:** it throws away most of the normal rows, and its probabilities are not calibrated, so the threshold (0.317) is only meaningful for this model.

## 4. The threshold is stored with the model
`FraudModel` (an MLflow pyfunc) holds the estimator, the threshold and the feature list. The registry alias `@champion` points at the whole bundle, so promotion is a registry operation and needs no code deploy.

## 5. Known issue: the recall target slipped on test (82% on val → 75% on test)
The V-features move over time. PSI flags 20–25% of columns between any two windows even without a simulated shift. With the threshold fixed from val, the test window loses recall. The options were:
- Re-tune on test. That would invalidate the test number, so I rejected it.
- Lower the threshold to keep 80% on test. Precision falls from 0.84 to 0.46, and 68 good customers are flagged per 57k transactions instead of 10. That is a product decision.
- **Retrain on recent labelled data.** This is the retrain flow, and the challenger recovered recall from 71% to 75% on the newest window.

In a real system, fraud labels (chargebacks) arrive weeks late, so a retrain can only use data that is weeks old. That lag is the main limit on how fast this loop can react.

## 6. Drift monitor settings
- **PSI > 0.2 per column** instead of Evidently's default normed Wasserstein > 0.1. The default flagged 76–79% of columns on every unshifted window.
- **log1p(Amount)** instead of raw Amount. PSI uses equal-width bins, and a ×3 shift in raw amounts scored only 0.075.
- **Alarm = 30% of columns OR any key feature drifted.** The key features are the top XGBoost importances (V17, V14, V10, V12), plus amount. V4 was left out because it crossed PSI 0.2 in every unshifted window.
- **Measured:** 1 false alarm in 4 unshifted windows (V12 on val), and 2 of 2 simulated shifts caught.

These settings were chosen by looking at these same windows, so the false-alarm rate is optimistic. It would need checking on more history.

## 7. Promotion rule
Promote only if the challenger's PR-AUC is at least 0.005 higher on the newest window **and** its recall is no lower. Recall comes first because missing fraud is the expensive error. **Cost:** a challenger that is much more precise at slightly lower recall would never be promoted.

## 8. Serving
One uvicorn worker, with the model loaded at startup. p95 is 5 ms at 1 user. Throughput tops out at about 155 req/s on 2 vCPUs, so scale out with workers or replicas rather than tuning the model.
