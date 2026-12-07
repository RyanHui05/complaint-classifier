"""How complete is each month? Narratives were published only after the company responded and the text was
scrubbed, so the newest months at the capture date are missing narratives that would have appeared later.

For each month received (2023-09 on): web complaints, those with consent to publish, and those whose narrative is
already in the archive. Writes outputs/narrative_completeness.csv.
"""
from __future__ import annotations

import os, zipfile
import pandas as pd

from .config import ARCHIVE_ZIP, OUTPUTS


def run(chunksize=250_000) -> dict:
    cols = ["Date received", "Submitted via", "Consumer consent provided?", "Consumer complaint narrative"]
    parts = []
    with zipfile.ZipFile(ARCHIVE_ZIP) as z, z.open("complaints.csv") as f:
        for ch in pd.read_csv(f, usecols=cols, dtype=str, chunksize=chunksize, keep_default_na=False):
            ch = ch[ch["Date received"] >= "2023-09-01"]
            g = pd.DataFrame({"month": ch["Date received"].str[:7],
                              "web": ch["Submitted via"] == "Web",
                              "consent": ch["Consumer consent provided?"] == "Consent provided",
                              "narrative": ch["Consumer complaint narrative"].str.strip().str.len() > 0})
            parts.append(g.groupby("month")[["web", "consent", "narrative"]].sum().assign(
                all=g.groupby("month").size()))
    t = pd.concat(parts).groupby(level=0).sum()
    t["narrative_per_consent"] = (t.narrative / t.consent).round(4)
    t["narrative_per_web"] = (t.narrative / t.web).round(4)
    os.makedirs(OUTPUTS, exist_ok=True)
    t.to_csv(os.path.join(OUTPUTS, "narrative_completeness.csv"))
    return t.to_dict("index")
