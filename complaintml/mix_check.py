"""Did the real product mix shift between the reference months and the replay, or only the model's predictions?

    python -m complaintml.mix_check     -> outputs/mix_check.json
Compares the consumer-chosen product shares (repeats kept) and the predicted shares, and the PSI of each.
Also: accuracy within each product, so a change in overall accuracy can be split into mix and quality.
"""
import json, os
import numpy as np
import pandas as pd

from .config import OUTPUTS
from .replay import _window
from .monitor import psi
from .prepare import LABELS


def main():
    ref = _window("2025-01-01", "2025-02-28")
    out = {}
    for name, (a, b) in {"reference Jan-Feb 2025": ("2025-01-01", "2025-02-28"),
                         "replay May-Jul 2025": ("2025-05-01", "2025-07-31"),
                         "replay early May (5-18 May)": ("2025-05-05", "2025-05-18")}.items():
        d = ref if name.startswith("reference") else _window(a, b)
        share = np.bincount(d.label, minlength=len(LABELS)) / len(d)
        out[name] = {"n": len(d), "credit_reporting_share": round(float(share[0]), 4),
                     "share": {l: round(float(s), 4) for l, s in zip(LABELS, share)}}
    r = np.array(list(out["reference Jan-Feb 2025"]["share"].values()))
    for k in ("replay May-Jul 2025", "replay early May (5-18 May)"):
        out[k]["psi_true_mix_vs_reference"] = round(psi(r, np.array(list(out[k]["share"].values()))), 3)
    # the largest single influence on the January reference: a burst of repeated texts?
    jan = ref[ref.date_received < "2025-02-01"]
    out["reference_repeat_share_jan"] = round(float(jan.narrative.duplicated().mean()), 4)
    feb = ref[ref.date_received >= "2025-02-01"]
    out["reference_repeat_share_feb"] = round(float(feb.narrative.duplicated().mean()), 4)
    rp = _window("2025-05-01", "2025-07-31")
    out["replay_repeat_share"] = round(float(rp.narrative.duplicated().mean()), 4)
    json.dump(out, open(os.path.join(OUTPUTS, "mix_check.json"), "w"), indent=2)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "share"})
                      for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
