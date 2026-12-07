"""Paths and fixed settings for the pipeline. Dates are set after profiling (see docs/PLAN.md)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
ARCHIVE_ZIP = os.path.join(DATA, "raw_archive_2025-12-09", "complaints.csv.zip")
CURRENT_ZIP = os.path.join(DATA, "raw", "complaints.csv.zip")          # official file, 6 Dec 2026, no narratives
INTERIM = os.path.join(DATA, "interim")
PROCESSED = os.path.join(DATA, "processed")
MODELS = os.path.join(ROOT, "models")
OUTPUTS = os.path.join(ROOT, "outputs")

INGEST_FROM = "2022-01-01"     # wide enough to choose the modelling window from the profile

# Modelling window (docs/PLAN.md): CFPB's current product list starts in Aug 2023, so the window opens in Sep 2023.
SPLITS = {                      # by date received, inclusive
    "train":  ("2023-09-01", "2024-12-31"),
    "val":    ("2025-01-01", "2025-02-28"),
    "test":   ("2025-03-01", "2025-04-30"),
    "replay": ("2025-05-01", "2025-07-31"),   # monitoring replay (13 weeks)
}
# Narratives were published with a lag; at the 9 Dec 2025 capture they cover 26-28% of web complaints each month
# through Jul 2025, then 22% (Aug), 16% (Sep), 5% (Oct): months from Aug 2025 on are incomplete and are not used
# (outputs/narrative_completeness.csv).
TRAIN_CAP_PER_CLASS = 40_000    # credit reporting is ~3/4 of complaints; cap each class for training only
MIN_CHARS = 20
