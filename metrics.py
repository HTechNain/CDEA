"""Metrics, threshold tuning and saving eval outputs."""
from __future__ import annotations

from sklearn.metrics import accuracy_score
from sklearn.metrics import auc
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_curve
import json
import numpy as np
from config import ALL_LABELS, ERRORS

# Metrics

def compute_metrics(probs: np.ndarray, labels: np.ndarray, thresholds) -> dict:
    pred = (probs > np.asarray(thresholds)[None, :]).astype(int)
    out = {}
    for j, name in enumerate(ERRORS):
        l, p = labels[:, j].astype(int), pred[:, j]
        try:
            fpr, tpr, _ = roc_curve(l, probs[:, j])
            roc = float(auc(fpr, tpr))
        except ValueError:
            roc = float("nan")
        out[name] = {"accuracy": accuracy_score(l, p), "precision": precision_score(l, p, zero_division=0),
                     "recall": recall_score(l, p, zero_division=0), "f1": f1_score(l, p, zero_division=0),
                     "auc": roc, "threshold": float(thresholds[j])}
    out["macro_f1"] = float(np.mean([out[n]["f1"] for n in ERRORS]))
    out["exact_match"] = float((pred == labels.astype(int)).all(1).mean())
    # 5-way view: predicted class = most confident error above its threshold, else consistent
    true5 = np.where(labels.sum(1) == 0, 0, labels.argmax(1) + 1)
    margin = probs - np.asarray(thresholds)[None, :]
    pred5 = np.where(margin.max(1) > 0, margin.argmax(1) + 1, 0)
    out["five_way_accuracy"] = float((true5 == pred5).mean())
    out["five_way_confusion"] = confusion_matrix(true5, pred5, labels=list(range(5))).tolist()
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in out.items()}


def tune_thresholds(probs, labels, lo=0.05, hi=0.95, step=0.01):
    ts = []
    for j in range(len(ERRORS)):
        grid = np.arange(lo, hi + 1e-9, step)
        f1s = [f1_score(labels[:, j], (probs[:, j] > t).astype(int), zero_division=0) for t in grid]
        ts.append(float(round(grid[int(np.argmax(f1s))], 2)))
    return ts


def print_metrics(title, m):
    print(f"\n  {title}: macro-F1 {m['macro_f1']:.4f}   5-way acc {m['five_way_accuracy']:.4f}"
          f"   exact match {m['exact_match']:.4f}")
    print(f"  {'type':<12}{'thr':>6}{'prec':>8}{'rec':>8}{'F1':>8}{'AUC':>8}")
    for n in ERRORS:
        x = m[n]
        print(f"  {n:<12}{x['threshold']:>6.2f}{x['precision']:>8.4f}{x['recall']:>8.4f}"
              f"{x['f1']:>8.4f}{x['auc']:>8.4f}")

def save_eval(out_dir, tag, ds, probs, labels, idxs, metrics, model_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = ds.df.iloc[idxs][["image_id", "text"] + ALL_LABELS].copy()
    for j, n in enumerate(ERRORS):
        df[f"p_{n}"] = probs[:, j]
    df.to_csv(out_dir / f"predictions_{tag}.csv", index=False)
    (out_dir / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    cm = np.array(metrics["five_way_confusion"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=ALL_LABELS, yticklabels=ALL_LABELS)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].set_title(f"{model_name} — {tag} (5-way)")
    for j, n in enumerate(ERRORS):
        fpr, tpr, _ = roc_curve(labels[:, j], probs[:, j])
        axes[1].plot(fpr, tpr, label=f"{n} AUC={auc(fpr, tpr):.3f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].legend()
    axes[1].set_title("ROC")
    plt.tight_layout()
    plt.savefig(out_dir / f"eval_{tag}.png", dpi=200)
    plt.close()

