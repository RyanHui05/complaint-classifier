"""Stage 3 (profile) and stage 4 (prepare): labels, text cleaning, de-duplication and the time-based split."""
from __future__ import annotations

import hashlib, json, os, re
import numpy as np
import pandas as pd

from .config import INTERIM, PROCESSED, OUTPUTS, SPLITS, TRAIN_CAP_PER_CLASS, MIN_CHARS

# Short names for CFPB's product categories (current list, from Aug 2023)
SHORT = {
    "Credit reporting or other personal consumer reports": "Credit reporting",
    "Debt collection": "Debt collection",
    "Checking or savings account": "Checking or savings",
    "Money transfer, virtual currency, or money service": "Money transfer / crypto",
    "Credit card": "Credit card",
    "Mortgage": "Mortgage",
    "Vehicle loan or lease": "Vehicle loan or lease",
    "Student loan": "Student loan",
    "Payday loan, title loan, personal loan, or advance loan": "Payday / personal loan",
    "Prepaid card": "Prepaid card",
    "Debt or credit management": "Debt or credit management",
}
LABELS = list(SHORT.values())
_NONALPHA = re.compile(r"[^a-z]+")


def dedup_key(text: str) -> str:
    """Same key for texts that differ only in case, punctuation, digits or spacing (templated letters)."""
    return hashlib.sha1(_NONALPHA.sub(" ", text.lower()).strip().encode()).hexdigest()


def run(seed=0) -> dict:
    os.makedirs(PROCESSED, exist_ok=True)
    d = _load(["complaint_id", "date_received", "product", "sub_product", "issue", "company", "state", "narrative"])
    d["date_received"] = pd.to_datetime(d.date_received)
    rep = {"rows_in": len(d)}
    lo, hi = SPLITS["train"][0], SPLITS["replay"][1]
    d = d[(d.date_received >= lo) & (d.date_received <= hi)]
    rep["rows_in_window"] = len(d)
    unknown = d[~d["product"].isin(SHORT)]
    rep["rows_old_product_names_dropped"] = len(unknown)        # complaints filed in the old list during Sep 2023
    rep["old_product_names"] = unknown["product"].value_counts().to_dict()
    d = d[d["product"].isin(SHORT)].copy()
    d["text"] = d.narrative.str.strip()
    short = d.text.str.len() < MIN_CHARS
    rep["rows_too_short"] = int(short.sum())
    d = d[~short]
    d["label_name"] = d["product"].map(SHORT)
    d["label"] = d.label_name.map({n: i for i, n in enumerate(LABELS)})
    d["key"] = [dedup_key(t) for t in d.text]
    d["split"] = ""
    for s, (a, b) in SPLITS.items():
        d.loc[(d.date_received >= a) & (d.date_received <= b), "split"] = s
    d = d.sort_values(["date_received", "complaint_id"])

    # De-duplicate: the same (normalised) text inside a split counts once; a val/test text already seen in an
    # earlier split is removed so the test measures new text. The replay keeps repeats (production sees them).
    seen, dups = set(), {}
    keep = np.ones(len(d), bool)
    for s in ["train", "val", "test"]:
        m = (d.split == s).to_numpy()
        k = d.key.to_numpy()
        first_in_split = ~pd.Series(k[m]).duplicated().to_numpy()
        not_seen = np.array([x not in seen for x in k[m]])
        idx = np.where(m)[0]
        keep[idx] = first_in_split & not_seen
        dups[s] = {"rows": int(m.sum()), "duplicate_within_split": int((~first_in_split).sum()),
                   "seen_in_earlier_split": int((first_in_split & ~not_seen).sum()), "kept": int(keep[idx].sum())}
        seen.update(k[m])
    rep["dedup"] = dups
    d = d[keep]

    # Natural class mix of the training period (after de-duplication): the prior used to correct the model's
    # probabilities, since training rows are capped per class.
    tr = d[d.split == "train"]
    prior = tr.label.value_counts(normalize=True).reindex(range(len(LABELS)), fill_value=0)
    rep["train_period_mix"] = {LABELS[i]: round(float(p), 4) for i, p in prior.items()}
    rng = np.random.default_rng(seed)
    capped = [g if len(g) <= TRAIN_CAP_PER_CLASS else g.iloc[np.sort(rng.choice(len(g), TRAIN_CAP_PER_CLASS, replace=False))]
              for _, g in tr.groupby("label")]
    tr = pd.concat(capped).sort_values("date_received")
    rep["train_rows_after_cap"] = tr.label_name.value_counts().to_dict()

    cols = ["complaint_id", "date_received", "label", "label_name", "text", "sub_product", "issue", "company", "state"]
    out = {"train": tr, **{s: d[d.split == s] for s in ["val", "test", "replay"]}}
    for s, df in out.items():
        df[cols].to_parquet(os.path.join(PROCESSED, f"{s}.parquet"), index=False)
        rep[f"{s}_rows"] = len(df)
    json.dump({"labels": LABELS, "train_prior": prior.tolist()}, open(os.path.join(PROCESSED, "labels.json"), "w"), indent=2)
    json.dump(rep, open(os.path.join(PROCESSED, "prepare_report.json"), "w"), indent=2, default=str)
    return rep


def _load(cols):
    return pd.read_parquet(os.path.join(INTERIM, "complaints.parquet"), columns=cols)


def profile() -> dict:
    os.makedirs(OUTPUTS, exist_ok=True)
    d = _load(["date_received", "product", "submitted_via"])
    d["month"] = pd.to_datetime(d.date_received).dt.to_period("M").astype(str)
    by_month = d.groupby("month").size().rename("n")
    by_month.to_csv(os.path.join(OUTPUTS, "profile_by_month.csv"))
    pm = d.groupby(["month", "product"]).size().unstack(fill_value=0)
    pm.to_csv(os.path.join(OUTPUTS, "profile_product_by_month.csv"))
    first_last = pd.DataFrame({"first_month": pm.apply(lambda c: c[c > 0].index.min()),
                               "last_month": pm.apply(lambda c: c[c > 0].index.max()),
                               "total": pm.sum()}).sort_values("total", ascending=False)
    first_last.to_csv(os.path.join(OUTPUTS, "profile_products.csv"))
    return {"rows": len(d), "months": f"{by_month.index.min()} .. {by_month.index.max()}",
            "by_month_tail": by_month.tail(18).to_dict(), "products": first_last.to_dict("index"),
            "submitted_via": d.submitted_via.value_counts().to_dict()}
