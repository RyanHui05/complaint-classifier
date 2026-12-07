"""Provenance check: does the archived copy match CFPB's own current file?

The narratives come from an Internet Archive capture (9 Dec 2025) of CFPB's official bulk file, because CFPB stopped
publishing narratives in Aug 2026. Today's official file (6 Dec 2026) has every other field. For every complaint in
the ingested data, look it up in today's file and compare the fields both files share. A near-100% match means the
archived copy is a faithful copy of CFPB's data (narratives aside, which today's file no longer has).
"""
from __future__ import annotations

import json, os, zipfile
import pandas as pd

from .config import CURRENT_ZIP, INTERIM, OUTPUTS

FIELDS = {"Complaint ID": "complaint_id", "Date received": "date_received", "Product": "product",
          "Issue": "issue", "Company": "company", "State": "state", "Submitted via": "submitted_via",
          "Company response to consumer": "company_response"}


def run(chunksize=500_000) -> dict:
    ours = pd.read_parquet(os.path.join(INTERIM, "complaints.parquet"), columns=list(FIELDS.values()))
    ours["date_received"] = ours.date_received.astype(str)
    ours = ours.set_index("complaint_id")
    found = []
    with zipfile.ZipFile(CURRENT_ZIP) as z, z.open("complaints.csv") as f:
        for ch in pd.read_csv(f, usecols=list(FIELDS), dtype=str, chunksize=chunksize, keep_default_na=False):
            ch = ch.rename(columns=FIELDS)
            found.append(ch[ch.complaint_id.isin(ours.index)])
    cur = pd.concat(found).drop_duplicates("complaint_id").set_index("complaint_id")
    both = ours.join(cur, how="inner", lsuffix="_archive", rsuffix="_current")
    rep = {"archived_rows": len(ours), "found_in_current_file": len(both),
           "share_found": round(len(both) / len(ours), 6), "field_match_rate": {}}
    for c in FIELDS.values():
        if c == "complaint_id":
            continue
        a, b = both[f"{c}_archive"], both[f"{c}_current"]
        rep["field_match_rate"][c] = round(float((a == b).mean()), 6)
    # the company's response can legitimately change after the capture (e.g. 'In progress' -> closed)
    cr = both[both.company_response_archive != both.company_response_current]
    rep["company_response_changes"] = (cr.groupby(["company_response_archive", "company_response_current"]).size()
                                       .sort_values(ascending=False).head(8).rename("n").reset_index()
                                       .to_dict("records"))
    for folder in (INTERIM, OUTPUTS):            # outputs/ is the copy kept with the code
        json.dump(rep, open(os.path.join(folder, "verify_report.json"), "w"), indent=2)
    return rep
