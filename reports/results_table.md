| model | val PR-AUC | test PR-AUC | test precision @ val threshold | test recall | frauds caught / 10k | good customers flagged / 10k |
|---|---|---|---|---|---|---|
| logreg_balanced | 0.845 | 0.770 [0.668, 0.864] | 0.953 [0.886, 1.0] | 0.569 (41/72) | 7.20 | 0.35 |
| xgb_scale_pos_weight | 0.811 | 0.772 [0.669, 0.862] | 0.857 [0.759, 0.937] | 0.750 (54/72) | 9.48 | 1.58 |
| xgb_unweighted | 0.836 | 0.795 [0.701, 0.879] | 0.794 [0.697, 0.886] | 0.750 (54/72) | 9.48 | 2.46 |
| xgb_undersample_1to50 **(champion)** | 0.855 | 0.774 [0.674, 0.872] | 0.844 [0.75, 0.931] | 0.750 (54/72) | 9.48 | 1.76 |
