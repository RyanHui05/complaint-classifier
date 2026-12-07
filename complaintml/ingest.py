"""Stage 1, ingest: stream the archived CFPB file into Parquet, with schema and quality checks.

Reads data/raw_archive_2025-12-09/complaints.csv.zip in chunks (the CSV inside is several GB), keeps complaints
received on or after INGEST_FROM that have a consumer narrative, and writes data/interim/complaints.parquet.
Writes data/interim/ingest_report.json: file fingerprint, row counts at each filter, and check results.
"""
from __future__ import annotations

import hashlib, json, os, zipfile
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import ARCHIVE_ZIP, INTERIM, INGEST_FROM, OUTPUTS

COLUMNS = {
    "Complaint ID": "complaint_id", "Date received": "date_received", "Product": "product",
    "Sub-product": "sub_product", "Issue": "issue", "Sub-issue": "sub_issue", "Company": "company",
    "State": "state", "Submitted via": "submitted_via", "Company response to consumer": "company_response",
    "Timely response?": "timely", "Consumer complaint narrative": "narrative",
}
SCHEMA = pa.schema([(v, pa.string()) for v in COLUMNS.values() if v != "date_received"]
                   + [("date_received", pa.date32())])


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def run(chunksize=250_000) -> dict:
    os.makedirs(INTERIM, exist_ok=True)
    out = os.path.join(INTERIM, "complaints.parquet")
    rep = {"source_zip": os.path.relpath(ARCHIVE_ZIP, os.path.dirname(INTERIM)), "sha256": sha256(ARCHIVE_ZIP),
           "rows_read": 0, "rows_bad_date": 0, "rows_before_window": 0, "rows_no_narrative": 0,
           "rows_written": 0, "duplicate_ids": 0}
    seen = set()
    with zipfile.ZipFile(ARCHIVE_ZIP) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as f:
            header = pd.read_csv(f, nrows=0).columns.tolist()
        missing = [c for c in COLUMNS if c not in header]
        if missing:
            raise ValueError(f"schema check failed: missing columns {missing}")
        rep["columns_in_file"] = header
        writer = pq.ParquetWriter(out, SCHEMA, compression="zstd")
        with z.open(name) as f:
            for ch in pd.read_csv(f, usecols=list(COLUMNS), dtype=str, chunksize=chunksize, keep_default_na=False):
                ch = ch.rename(columns=COLUMNS)
                rep["rows_read"] += len(ch)
                d = pd.to_datetime(ch.date_received, errors="coerce", format="%Y-%m-%d")
                rep["rows_bad_date"] += int(d.isna().sum())
                keep = d.notna() & (d >= pd.Timestamp(INGEST_FROM))
                rep["rows_before_window"] += int((d.notna() & ~keep).sum())
                ch, d = ch[keep], d[keep]
                has = ch.narrative.str.strip().str.len() > 0
                rep["rows_no_narrative"] += int((~has).sum())
                ch, d = ch[has].copy(), d[has]
                ch["date_received"] = d.dt.date
                dup = ch.complaint_id.isin(seen) | ch.complaint_id.duplicated()
                rep["duplicate_ids"] += int(dup.sum())
                ch = ch[~dup]
                seen.update(ch.complaint_id)
                writer.write_table(pa.Table.from_pandas(ch[SCHEMA.names], schema=SCHEMA, preserve_index=False))
                rep["rows_written"] += len(ch)
        writer.close()
    rep["checks"] = {
        "all expected columns present": True,
        "no unparseable dates": rep["rows_bad_date"] == 0,
        "complaint ids unique": rep["duplicate_ids"] == 0,
        "rows written > 0": rep["rows_written"] > 0,
    }
    for folder in (INTERIM, OUTPUTS):            # outputs/ is the copy kept with the code
        json.dump(rep, open(os.path.join(folder, "ingest_report.json"), "w"), indent=2)
    return rep
