"""Evaluation: accuracy and macro-F1 with bootstrap intervals, calibration, temperature scaling, and
confidence-based routing (send a complaint automatically only when the model is confident enough)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import f1_score, confusion_matrix


def metrics(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    return {"accuracy": float((y == pred).mean()), "macro_f1": float(f1_score(y, pred, average="macro"))}


def bootstrap_ci(y, pred, n=1000, seed=0, level=0.95) -> dict:
    """Percentile bootstrap over complaints for accuracy and macro-F1."""
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(seed)
    acc, f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        acc.append((y[i] == pred[i]).mean())
        f1.append(f1_score(y[i], pred[i], average="macro"))
    a = (1 - level) / 2
    return {"accuracy_ci": [float(np.quantile(acc, a)), float(np.quantile(acc, 1 - a))],
            "macro_f1_ci": [float(np.quantile(f1, a)), float(np.quantile(f1, 1 - a))]}


def paired_bootstrap_diff(y, pred_a, pred_b, n=1000, seed=0) -> dict:
    """Difference in accuracy (a - b) on the same complaints, with a 95% interval."""
    y, pa_, pb = map(np.asarray, (y, pred_a, pred_b))
    ca, cb = (pa_ == y).astype(float), (pb == y).astype(float)
    rng = np.random.default_rng(seed)
    d = [(ca[i] - cb[i]).mean() for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return {"diff": float((ca - cb).mean()), "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}


def ece(probs, y, bins=15) -> float:
    """Expected calibration error of the top-class probability (equal-width bins)."""
    probs, y = np.asarray(probs), np.asarray(y)
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def reliability(probs, y, bins=10) -> pd.DataFrame:
    probs, y = np.asarray(probs), np.asarray(y)
    conf, pred = probs.max(1), probs.argmax(1)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    df = pd.DataFrame({"bin": b, "conf": conf, "correct": pred == y})
    return df.groupby("bin").agg(n=("conf", "size"), mean_conf=("conf", "mean"), accuracy=("correct", "mean")).reset_index()


def fit_temperature(logits, y) -> float:
    """One temperature T > 0 minimising validation log loss of softmax(logits / T)."""
    logits, y = np.asarray(logits, float), np.asarray(y)

    def nll(t):
        return -log_softmax(logits / t, axis=1)[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def apply_temperature(logits, t) -> np.ndarray:
    return softmax(np.asarray(logits, float) / t, axis=1)


def coverage_curve(probs, y, thresholds=None) -> pd.DataFrame:
    """For each confidence threshold: share of complaints routed automatically and their accuracy."""
    probs, y = np.asarray(probs), np.asarray(y)
    conf, pred = probs.max(1), probs.argmax(1)
    thresholds = np.linspace(0, 0.99, 100) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        m = conf >= t
        rows.append((t, m.mean(), (pred[m] == y[m]).mean() if m.any() else np.nan))
    return pd.DataFrame(rows, columns=["threshold", "coverage", "accuracy"])


def pick_threshold(probs, y, target_accuracy=0.95) -> float:
    """Lowest confidence threshold whose auto-routed complaints reach `target_accuracy` (on validation data)."""
    c = coverage_curve(probs, y, thresholds=np.linspace(0, 0.999, 1000))
    ok = c[c.accuracy >= target_accuracy]
    return float(ok.threshold.min()) if len(ok) else 1.0


def confusion(y, pred, labels) -> pd.DataFrame:
    k = len(labels)
    return pd.DataFrame(confusion_matrix(y, pred, labels=list(range(k))), index=labels, columns=labels)


def per_class(y, pred, labels) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(len(labels))), zero_division=0)
    return pd.DataFrame({"label": labels, "precision": p, "recall": r, "f1": f, "support": s})
