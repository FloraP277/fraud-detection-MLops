"""CI model gate: fail the build if the champion's held-out test metrics fall below the floor."""
import argparse
import json
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--min-test-pr-auc", type=float, required=True)
ap.add_argument("--min-test-recall", type=float, required=True)
a = ap.parse_args()
r = json.load(open("reports/train_results.json"))
champ = next(x for x in r["runs"] if x["name"] == r["champion"]["name"])
t = champ["test"]
print(f"champion={champ['name']} test PR-AUC={t['pr_auc']:.3f} recall={t['recall']:.3f} precision={t['precision']:.3f}")
fails = []
if t["pr_auc"] < a.min_test_pr_auc:
    fails.append(f"PR-AUC {t['pr_auc']:.3f} < {a.min_test_pr_auc}")
if t["recall"] < a.min_test_recall:
    fails.append(f"recall {t['recall']:.3f} < {a.min_test_recall}")
if fails:
    print("GATE FAILED:", "; ".join(fails))
    sys.exit(1)
print("gate passed")
