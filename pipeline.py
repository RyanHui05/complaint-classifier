"""Run the pipeline, stage by stage. Each stage writes its outputs and a JSON report; later stages read them.

    python pipeline.py ingest        # archived CSV -> data/interim/complaints.parquet  (+ ingest_report.json)
    python pipeline.py verify        # compare with CFPB's current official file         (+ verify_report.json)
    python pipeline.py profile       # counts by month and product                       (outputs/profile_*.csv)
    python pipeline.py prepare       # labels, cleaning, de-duplication, time split      (data/processed/*.parquet)
    python pipeline.py train_baseline
    python pipeline.py train_transformer
    python pipeline.py evaluate      # test-set comparison, model choice, promotion
    python pipeline.py monitor       # weekly replay after training
    python pipeline.py all
"""
import json, sys, time

STAGES = ["ingest", "verify", "profile", "prepare", "train_baseline", "train_transformer", "evaluate", "monitor"]


def run(stage):
    t0 = time.time()
    if stage == "ingest":
        from complaintml import ingest
        rep = ingest.run()
    elif stage == "verify":
        from complaintml import verify
        rep = verify.run()
    elif stage == "profile":
        from complaintml import prepare
        rep = prepare.profile()
    elif stage == "prepare":
        from complaintml import prepare
        rep = prepare.run()
    elif stage == "train_baseline":
        from complaintml import train
        rep = train.baseline()
    elif stage == "train_transformer":
        from complaintml import train
        rep = train.transformer()
    elif stage == "evaluate":
        from complaintml import train
        rep = train.evaluate_and_select()
    elif stage == "monitor":
        from complaintml import replay
        rep = replay.run()
    else:
        raise SystemExit(f"unknown stage {stage}; choose from {STAGES} or all")
    print(json.dumps(rep, indent=2, default=str)[:4000])
    print(f"[{stage}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    for s in (STAGES if sys.argv[1] == "all" else sys.argv[1:]):
        run(s)
