"""Figures and error analysis from the evaluation outputs.

    python -m complaintml.report
Writes outputs/fig_per_class.png, fig_routing.png, fig_calibration.png, fig_confusion.png, error_analysis.json
"""
from __future__ import annotations

import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import OUTPUTS, PROCESSED
from . import plotstyle as PS, evaluate as E

PS.apply()
NAMES = {"tfidf_logreg": "TF-IDF + logistic regression", "distilroberta": "DistilRoBERTa (fine-tuned)"}
COL = {"tfidf_logreg": PS.ORANGE, "distilroberta": PS.BLUE}


def per_class_fig(labels):
    pcs = {n: pd.read_csv(os.path.join(OUTPUTS, f"per_class_{n}.csv")) for n in NAMES}
    order = pcs["distilroberta"].sort_values("support", ascending=True).label.tolist()
    fig, ax = plt.subplots(figsize=(8, 5.2))
    yy = np.arange(len(order))
    for k, (n, df) in enumerate(pcs.items()):
        d = df.set_index("label").loc[order]
        ax.barh(yy + (k - 0.5) * 0.38, d.f1, height=0.34, color=COL[n], label=NAMES[n])
    sup = pcs["distilroberta"].set_index("label").loc[order].support
    ax.set_yticks(yy, [f"{l}  ({s:,})" for l, s in zip(order, sup)])
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 on the test months (number of test complaints in brackets)")
    ax.set_title("F1 by product on the test months: the transformer is ahead on all 11")
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(OUTPUTS, "fig_per_class.png"))


def routing_fig(res):
    fig, ax = plt.subplots(figsize=(7, 4))
    for n in NAMES:
        c = pd.read_csv(os.path.join(OUTPUTS, f"coverage_{n}.csv"))
        ax.plot(c.coverage, c.accuracy, color=COL[n], label=NAMES[n])
        ax.scatter([res[n]["auto_share"]], [res[n]["auto_accuracy"]], color=COL[n], s=50, zorder=3,
                   edgecolor="white", linewidth=1.5)
    ax.axhline(0.95, color=PS.REF, lw=1, ls="--")
    ax.set_xlabel("share of complaints routed automatically")
    ax.set_ylabel("accuracy of those complaints")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("Route automatically only when confident (dots: threshold set on validation)")
    ax.legend(loc="lower left")
    fig.savefig(os.path.join(OUTPUTS, "fig_routing.png"))


def calibration_fig():
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=PS.REF, lw=1, ls="--")
    for n in NAMES:
        r = pd.read_csv(os.path.join(OUTPUTS, f"reliability_{n}.csv"))
        r = r[r.n >= 50]
        ax.plot(r.mean_conf, r.accuracy, marker="o", color=COL[n], label=NAMES[n])
    ax.set_xlabel("stated confidence"); ax.set_ylabel("actual accuracy")
    ax.set_title("Calibration on the test months")
    ax.legend(loc="upper left")
    fig.savefig(os.path.join(OUTPUTS, "fig_calibration.png"))


def confusion_fig(name):
    c = pd.read_csv(os.path.join(OUTPUTS, f"confusion_{name}.csv"), index_col=0)
    rate = c.div(c.sum(1), axis=0)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(rate.to_numpy(), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"]), vmin=0, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(c)), c.index)
    ax.grid(False)
    for i in range(len(c)):
        for j in range(len(c)):
            v = rate.iat[i, j]
            if v >= 0.01:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.5 else PS.INK)
    ax.set_xlabel("predicted"); ax.set_ylabel("product chosen by the consumer")
    ax.set_title(f"Where {NAMES[name]} goes wrong (row = 100%)")
    fig.colorbar(im, ax=ax, fraction=0.04, format=matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.savefig(os.path.join(OUTPUTS, "fig_confusion.png"))


def error_analysis(name, labels):
    te = pd.read_parquet(os.path.join(PROCESSED, "test.parquet"))
    p = np.load(os.path.join(OUTPUTS, "logits", f"{name}_test_proba.npy"))
    te["pred"], te["conf"] = p.argmax(1), p.max(1)
    wrong = te[te.pred != te.label]
    pairs = (wrong.assign(pair=wrong.label_name + " -> " + wrong.pred.map(dict(enumerate(labels))))
             .pair.value_counts().head(10))
    # confident disagreements: is the model wrong, or did the consumer pick a product that doesn't fit the text?
    conf_wrong = wrong[wrong.conf >= 0.9]
    by_issue = (conf_wrong.assign(pred_name=conf_wrong.pred.map(dict(enumerate(labels))))
                .groupby(["label_name", "issue", "pred_name"]).size().sort_values(ascending=False).head(12))
    out = {"model": name, "test_rows": len(te), "errors": len(wrong),
           "top_confusions": pairs.to_dict(),
           "confident_errors": len(conf_wrong), "confident_error_share_of_errors": round(len(conf_wrong) / len(wrong), 4),
           "confident_errors_by_issue": {" | ".join(k): int(v) for k, v in by_issue.items()},
           "sample_confident_error_ids": conf_wrong.sample(min(40, len(conf_wrong)), random_state=0).complaint_id.tolist()}
    # Label overlap: when the model says "Credit reporting" but the consumer picked another product, how often does
    # the consumer's own Issue (chosen from CFPB's list for that product) say the complaint is about a credit report?
    cr = labels.index("Credit reporting")
    to_cr = wrong[(wrong.pred == cr)]
    about_report = to_cr.issue.str.contains("report", case=False)
    right_other = te[(te.pred == te.label) & (te.label != cr)]
    out["errors_predicted_credit_reporting"] = len(to_cr)
    out["their_issue_mentions_a_credit_report"] = int(about_report.sum())
    out["share_issue_mentions_report"] = round(float(about_report.mean()), 4)
    out["same_share_among_correct_non_credit_reporting"] = round(float(right_other.issue.str.contains("report", case=False).mean()), 4)
    out["debt_collection_credit_reporting_pair_share_of_errors"] = round(
        float(((wrong.label_name == "Debt collection") & (wrong.pred == cr)).sum()
              + ((wrong.label == cr) & (wrong.pred == labels.index("Debt collection"))).sum()) / len(wrong), 4)
    json.dump(out, open(os.path.join(OUTPUTS, "error_analysis.json"), "w"), indent=2)
    return out


def main():
    res = json.load(open(os.path.join(OUTPUTS, "test_results.json")))
    labels = json.load(open(os.path.join(PROCESSED, "labels.json")))["labels"]
    per_class_fig(labels); routing_fig(res); calibration_fig(); confusion_fig(res["selected"])
    print(json.dumps(error_analysis(res["selected"], labels), indent=2)[:3000])


if __name__ == "__main__":
    main()
