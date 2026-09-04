"""Module 10 — per-fold metrics, their summary, permutation chance level, JSON save.

The confound control is Module 10b, confound.py.
"""
import json
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from . import config as C


def metrics(y_true, y_pred, labels=None):
    return {"acc": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "cm": confusion_matrix(y_true, y_pred, labels=labels).tolist()}


def summarize(fold_metrics):
    keys = ["acc", "precision", "recall", "f1"]
    out = {k: (float(np.mean([m[k] for m in fold_metrics])), float(np.std([m[k] for m in fold_metrics]))) for k in keys}
    out["cm"] = np.sum([m["cm"] for m in fold_metrics], axis=0).tolist()
    return out


def permutation_chance(fit_predict, F, y, fold_iter, n_perm=200, seed=C.SEED):
    """Empirical chance: shuffle labels, rerun CV. Returns 95th percentile acc."""
    rng = np.random.default_rng(seed)
    accs = []
    folds = list(fold_iter)
    for _ in range(n_perm):
        yp = rng.permutation(y)
        a = [accuracy_score(yp[te], fit_predict(F[tr], yp[tr], F[te])) for tr, te in folds]
        accs.append(np.mean(a))
    return float(np.percentile(accs, 95)), float(np.mean(accs))


def print_cm(cm, labels):
    print("        " + " ".join(f"{l[:3]:>4}" for l in labels))
    for i, row in enumerate(cm):
        print(f"  {labels[i][:5]:6} " + " ".join(f"{v:4d}" for v in row))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
