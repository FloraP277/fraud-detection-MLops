"""Precision-recall curves for the first registered champion (v1), val vs test,
with the operating threshold marked. Writes reports/pr_curve.png."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from fraud.config import FEATURES, MLFLOW_URI, MODEL_NAME, REPORTS, TARGET_RECALL  # noqa: E402
from fraud.data import load, time_split, xy  # noqa: E402
from fraud.metrics import at_threshold  # noqa: E402
from fraud.model import load_fraud_model  # noqa: E402

mlflow.set_tracking_uri(MLFLOW_URI)
model, _ = load_fraud_model(f"models:/{MODEL_NAME}/1")
parts = time_split(load())
fig, ax = plt.subplots(figsize=(7, 5), dpi=130)
for split, color, dy in (("val", "#2563eb", 14), ("test", "#dc2626", -26)):
    X, y = xy(parts[split], FEATURES)
    s = model.score(X)
    p, r, _ = precision_recall_curve(y, s)
    m = at_threshold(y, s, model.threshold)
    ax.plot(r, p, color=color, lw=1.8, label=f"{split}  (PR-AUC {m['pr_auc']:.3f})")
    ax.scatter([m["recall"]], [m["precision"]], color=color, s=50, zorder=3, edgecolor="white")
    ax.annotate(f"thr {model.threshold:.2f}: P {m['precision']:.2f} / R {m['recall']:.2f}",
                (m["recall"], m["precision"]), textcoords="offset points", xytext=(-205, dy), color=color)
ax.axvline(TARGET_RECALL, color="#6b7280", ls="--", lw=1)
ax.text(TARGET_RECALL - 0.01, 0.30, f"target recall {TARGET_RECALL:.0%}", ha="right", color="#6b7280")
ax.set(xlabel="recall (share of fraud caught)", ylabel="precision (flags that are fraud)",
       xlim=(0, 1.02), ylim=(0, 1.02), title=f"{model.kind}: threshold picked on val, applied to test")
ax.legend(loc="lower left", frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(REPORTS / "pr_curve.png")
print("wrote", REPORTS / "pr_curve.png")
