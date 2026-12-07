"""Monitoring: replay complaints that arrived after training, week by week, as if the model were live.

Three kinds of signal, each with a fixed alert rule (set before the replay was run):
- input drift (no labels needed): text length, share of redacted tokens, share of words the model never saw in
  training, and the mix of predicted products (PSI against the validation weeks).
- confidence (no labels needed): mean top probability and the share routed automatically.
- quality (needs labels, which arrive later in practice): accuracy and macro-F1, overall and on auto-routed items.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

PSI_ALERT = 0.20             # population stability index: > 0.2 is the usual "significant shift" line
OOV_ALERT_PP = 2.0           # unseen-word share up more than 2 points on the validation level
AUTO_SHARE_ALERT_PP = 10.0   # share routed automatically down more than 10 points
ACC_ALERT_PP = 3.0           # weekly accuracy more than 3 points below validation, two weeks running
MIN_WEEK = 200               # weeks with fewer complaints are reported but not judged

_TOKEN = re.compile(r"[a-z][a-z]+")


def psi(expected: np.ndarray, actual: np.ndarray, eps=1e-4) -> float:
    e = np.clip(expected / expected.sum(), eps, None)
    a = np.clip(actual / actual.sum(), eps, None)
    return float(((a - e) * np.log(a / e)).sum())


def text_stats(texts: pd.Series, vocab: set | None) -> pd.DataFrame:
    toks = texts.str.lower().str.findall(_TOKEN)
    n = toks.str.len().clip(lower=1)
    out = pd.DataFrame({"chars": texts.str.len(),
                        "redacted_share": toks.apply(lambda t: sum(w.startswith("xx") for w in t)) / n})
    if vocab is not None:
        out["oov_share"] = toks.apply(lambda t: sum(w not in vocab for w in t)) / n
    return out


def weekly(df: pd.DataFrame, probs: np.ndarray, y: np.ndarray, threshold: float, n_labels: int,
           vocab: set | None) -> pd.DataFrame:
    """One row per week (Monday start): volume, drift signals, confidence and quality."""
    from sklearn.metrics import f1_score
    d = df[["date_received"]].copy()
    d["week"] = pd.to_datetime(d.date_received).dt.to_period("W-SUN").dt.start_time
    d["pred"], d["conf"], d["y"] = probs.argmax(1), probs.max(1), y
    d = pd.concat([d, text_stats(df.narrative.reset_index(drop=True), vocab).set_index(d.index)], axis=1)
    rows = []
    for w, g in d.groupby("week"):
        auto = g.conf >= threshold
        r = {"week": w, "n": len(g), "median_chars": g.chars.median(), "redacted_share": g.redacted_share.mean(),
             "mean_conf": g.conf.mean(), "auto_share": auto.mean(), "accuracy": (g.pred == g.y).mean(),
             "macro_f1": f1_score(g.y, g.pred, average="macro", labels=list(range(n_labels)), zero_division=0),
             "auto_accuracy": (g.pred[auto] == g.y[auto]).mean() if auto.any() else np.nan,
             "pred_mix": np.bincount(g.pred, minlength=n_labels)}
        if "oov_share" in g:
            r["oov_share"] = g.oov_share.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def add_alerts(w: pd.DataFrame, ref: dict) -> pd.DataFrame:
    """`ref` holds the validation-period levels: pred_mix, auto_share, accuracy and (optionally) oov_share."""
    w = w.copy()
    w["psi_pred_mix"] = [psi(ref["pred_mix"], m) for m in w.pred_mix]
    judged = w.n >= MIN_WEEK
    w["alert_mix"] = judged & (w.psi_pred_mix > PSI_ALERT)
    w["alert_auto_share"] = judged & ((ref["auto_share"] - w.auto_share) * 100 > AUTO_SHARE_ALERT_PP)
    low = judged & ((ref["accuracy"] - w.accuracy) * 100 > ACC_ALERT_PP)
    w["alert_accuracy"] = low & low.shift(1, fill_value=False)
    if "oov_share" in w and "oov_share" in ref:
        w["alert_oov"] = judged & ((w.oov_share - ref["oov_share"]) * 100 > OOV_ALERT_PP)
    return w
