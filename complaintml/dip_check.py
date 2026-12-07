"""What caused the accuracy dip in the weeks of 5 and 12 May 2025? Errors by consumer-chosen product and by
predicted product, early May vs June, plus how concentrated the early-May errors are in repeated texts.

    python -m complaintml.dip_check    -> outputs/dip_check.json
"""
import json, os
import numpy as np
import pandas as pd

from .config import OUTPUTS
from .replay import _window
from .prepare import LABELS
from . import registry as R


def main():
    p = R.Predictor()
    out = {}
    for name, (a, b) in {"early May (5-18 May)": ("2025-05-05", "2025-05-18"),
                         "June": ("2025-06-01", "2025-06-30")}.items():
        d = _window(a, b).reset_index(drop=True)
        d["pred"] = p.proba(d.narrative.tolist()).argmax(1)
        wrong = d[d.pred != d.label]
        pairs = (wrong.assign(pair=wrong.label.map(dict(enumerate(LABELS))) + " -> " + wrong.pred.map(dict(enumerate(LABELS))))
                 .pair.value_counts().head(5))
        rep = wrong.narrative.value_counts()
        out[name] = {"n": len(d), "accuracy": round(float((d.pred == d.label).mean()), 4),
                     "top_error_pairs": pairs.to_dict(),
                     "errors": len(wrong),
                     "errors_from_texts_repeated_10plus_times": int(rep[rep >= 10].sum()),
                     "distinct_texts_repeated_10plus_times_among_errors": int((rep >= 10).sum())}
    json.dump(out, open(os.path.join(OUTPUTS, "dip_check.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
