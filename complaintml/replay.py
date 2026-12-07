"""Stage 8: monitoring replay with the promoted model.

1. Normal operation: May-Jul 2025 (after the test months), every complaint as it arrived, repeats included.
2. Stress test: Aug-Oct 2025, months whose narratives were still incomplete at the capture date. This mimics a
   broken data feed (a selective sample arrives). Would the label-free monitors notice before anyone checks labels?

Reference levels come from the validation months (Jan-Feb 2025). Writes outputs/monitoring_weekly.csv,
outputs/monitoring_report.md and outputs/fig_monitoring.png.
"""
from __future__ import annotations

import json, os, pickle
import numpy as np
import pandas as pd

from .config import PROCESSED, INTERIM, OUTPUTS, MODELS
from . import monitor as M, registry as R
from .prepare import SHORT, LABELS


def _vocab():
    """Training vocabulary (single words) from the registered TF-IDF model, whichever model is in production."""
    d = os.path.join(MODELS, "tfidf_logreg")
    v = sorted(x for x in os.listdir(d) if os.path.exists(os.path.join(d, x, "card.json")))[-1]
    return pickle.load(open(os.path.join(d, v, "model", "model.pkl"), "rb")).vocabulary()


def _window(a, b):
    """Every complaint received in [a, b] as it arrived (repeats kept), with its label."""
    d = pd.read_parquet(os.path.join(INTERIM, "complaints.parquet"), columns=["date_received", "product", "narrative"])
    d["date_received"] = pd.to_datetime(d.date_received)
    d = d[(d.date_received >= a) & (d.date_received <= b) & d["product"].isin(SHORT)]
    d = d[d.narrative.str.strip().str.len() >= 20]
    return d.assign(label=d["product"].map(SHORT).map({n: i for i, n in enumerate(LABELS)}))


def run() -> dict:
    p = R.Predictor()
    vocab = _vocab()
    k = len(p.labels)
    # Reference = the validation months exactly as production would have seen them (repeats kept), so that it
    # is comparable with the replay stream. (A first run used the de-duplicated validation set; templated
    # repeats then made every replay week look shifted. See README.)
    va = _window("2025-01-01", "2025-02-28")
    pv = p.proba(va.narrative.tolist())
    st = M.text_stats(va.narrative.reset_index(drop=True), vocab)
    ref = {"pred_mix": np.bincount(pv.argmax(1), minlength=k).astype(float), "auto_share": float((pv.max(1) >= p.threshold).mean()),
           "accuracy": float((pv.argmax(1) == va.label.to_numpy()).mean()), "oov_share": float(st.oov_share.mean()),
           "median_chars": float(st.chars.median())}

    parts = []
    for name, df in [("normal (May-Jul 2025)", _window("2025-05-01", "2025-07-31")),
                     ("stress: incomplete months (Aug-Oct 2025)", _window("2025-08-01", "2025-10-31"))]:
        df = df.sort_values("date_received").reset_index(drop=True)
        pr = p.proba(df.narrative.tolist())
        w = M.weekly(df, pr, df.label.to_numpy(), p.threshold, k, vocab)
        parts.append(M.add_alerts(w, ref).assign(period=name))
    w = pd.concat(parts, ignore_index=True)
    mix = np.vstack(w.pred_mix.to_numpy())
    for i, lab in enumerate(p.labels):
        w[f"share_{lab}"] = mix[:, i] / mix.sum(1)
    w.drop(columns=["pred_mix"]).to_csv(os.path.join(OUTPUTS, "monitoring_weekly.csv"), index=False)
    json.dump({k2: (v.tolist() if isinstance(v, np.ndarray) else v) for k2, v in ref.items()},
              open(os.path.join(OUTPUTS, "monitoring_reference.json"), "w"), indent=2)
    _figure(w, ref, p)
    summ = {}
    for name, g in w.groupby("period", sort=False):
        flags = [c for c in g.columns if c.startswith("alert_")]
        summ[name] = {"weeks": len(g), "complaints": int(g.n.sum()), "accuracy_mean": float(g.accuracy.mean()),
                      "accuracy_min": float(g.accuracy.min()), "auto_share_mean": float(g.auto_share.mean()),
                      "psi_max": float(g.psi_pred_mix.max()),
                      **{f: int(g[f].sum()) for f in flags},
                      "first_alert_week": str(g[g[flags].any(axis=1)].week.min().date()) if g[flags].any(axis=None) else None}
    summ["reference"] = {k2: v for k2, v in ref.items() if k2 != "pred_mix"}
    json.dump(summ, open(os.path.join(OUTPUTS, "monitoring_summary.json"), "w"), indent=2, default=str)
    return summ


def _figure(w, ref, p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import plotstyle as PS
    PS.apply()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True)
    specs = [("psi_pred_mix", "Shift in predicted product mix (PSI)", M.PSI_ALERT, None),
             ("auto_share", "Share routed automatically", ref["auto_share"] - M.AUTO_SHARE_ALERT_PP / 100, "pct"),
             ("accuracy", "Accuracy (labels arrive later)", ref["accuracy"] - M.ACC_ALERT_PP / 100, "pct")]
    stress = w.period.str.startswith("stress")
    for ax, (col, title, line, fmt) in zip(axes, specs):
        ax.plot(w.week[~stress], w[col][~stress], color=PS.BLUE, lw=2, label="normal")
        ax.plot(w.week[stress], w[col][stress], color=PS.ORANGE, lw=2, label="incomplete months")
        ax.axhline(line, color=PS.REF, lw=1, ls="--")
        ax.set_title(title)
        if fmt == "pct":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
    axes[0].legend(loc="upper left")
    fig.suptitle("Weekly monitoring replay; dashed = alert line", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUTS, "fig_monitoring.png"))
