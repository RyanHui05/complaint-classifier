"""Latency and throughput of both registered models on the CPU (how the Docker image serves), plus one
end-to-end check of the real HTTP service.

    python serve/benchmark.py           -> outputs/latency.json
"""
from __future__ import annotations

import json, os, subprocess, sys, time
import numpy as np
import pandas as pd

os.environ["COMPLAINT_DEVICE"] = "cpu"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from complaintml import registry as R  # noqa: E402
from complaintml.config import PROCESSED, OUTPUTS  # noqa: E402


def latest(name):
    d = os.path.join(R.MODELS, name)
    return sorted(v for v in os.listdir(d) if os.path.exists(os.path.join(d, v, "card.json")))[-1]


def single(p, texts):
    ms = []
    for t in texts:
        t0 = time.perf_counter(); p.predict([t]); ms.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1)}


def main(n=300, batch=1000):
    import torch
    torch.set_num_threads(4)                      # a modest serving container, not the whole laptop
    te = pd.read_parquet(os.path.join(PROCESSED, "test.parquet")).sample(n + batch, random_state=0)
    texts = te.text.tolist()
    out = {"cpu_threads": 4, "texts": n, "median_chars": int(te.text.str.len().median())}
    for name in ("tfidf_logreg", "distilroberta"):
        p = R.Predictor(name, latest(name))
        p.predict(texts[:5])                     # warm-up
        r = single(p, texts[:n])
        t0 = time.perf_counter(); p.predict(texts[n:n + batch]); secs = time.perf_counter() - t0
        out[name] = {**r, "batch_throughput_per_s": round(batch / secs, 1)}
        print(name, out[name], flush=True)

    # end-to-end: start the real service, call it over HTTP, stop it
    import httpx
    env = {**os.environ, "PREDICTION_LOG": os.path.join(ROOT, "logs", "benchmark_predictions.jsonl")}
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "serve.app:app", "--port", "8765"], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                if httpx.get("http://127.0.0.1:8765/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(1)
        ms = []
        for t in texts[:100]:
            t0 = time.perf_counter()
            r = httpx.post("http://127.0.0.1:8765/predict", json={"texts": [t]}, timeout=30)
            ms.append((time.perf_counter() - t0) * 1000)
            assert r.status_code == 200
        bad = httpx.post("http://127.0.0.1:8765/predict", json={"texts": ["hi"]}, timeout=30).status_code
        out["http_end_to_end"] = {"model": httpx.get("http://127.0.0.1:8765/health").json()["model"],
                                  "p50_ms": round(float(np.percentile(ms, 50)), 1),
                                  "p95_ms": round(float(np.percentile(ms, 95)), 1),
                                  "too_short_input_status": bad}
        print(out["http_end_to_end"], flush=True)
    finally:
        srv.terminate()
    json.dump(out, open(os.path.join(OUTPUTS, "latency.json"), "w"), indent=2)
    return out


if __name__ == "__main__":
    main()
