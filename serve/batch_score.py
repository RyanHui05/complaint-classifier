"""Batch scoring: route a file of complaints (e.g. last night's) with the production model.

    python serve/batch_score.py input.csv output.csv [--text-column narrative] [--id-column complaint_id]

Reads the input in chunks, so the file can be larger than memory. Rows with text shorter than 20 characters are
not scored and are marked route = 'human_review' with reason 'too_short'.
"""
from __future__ import annotations

import argparse, os, sys, time
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from complaintml.registry import Predictor  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--text-column", default="narrative"); ap.add_argument("--id-column", default="complaint_id")
    ap.add_argument("--chunksize", type=int, default=5000)
    a = ap.parse_args(argv)
    p = Predictor()
    t0, n, first = time.time(), 0, True
    for ch in pd.read_csv(a.input, dtype=str, keep_default_na=False, chunksize=a.chunksize):
        text = ch[a.text_column].fillna("")
        ok = text.str.strip().str.len() >= 20
        res = pd.DataFrame({"id": ch[a.id_column], "product": "", "confidence": float("nan"),
                            "route": "human_review", "reason": "too_short"})
        if ok.any():
            pr = p.predict(text[ok].tolist(), top_k=1)
            res.loc[ok, "product"] = [r["product"] for r in pr]
            res.loc[ok, "confidence"] = [r["confidence"] for r in pr]
            res.loc[ok, "route"] = [r["route"] for r in pr]
            res.loc[ok, "reason"] = ""
        res = res.rename(columns={"id": a.id_column}).assign(model=p.card["version"])
        res.to_csv(a.output, mode="w" if first else "a", header=first, index=False)
        first, n = False, n + len(ch)
    print(f"scored {n} rows in {time.time() - t0:.1f}s with {p.card['name']}/{p.card['version']} -> {a.output}")


if __name__ == "__main__":
    main()
