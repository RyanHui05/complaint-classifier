"""Real-time serving: a FastAPI app that routes one or more complaints.

    uvicorn serve.app:app --port 8000          # from the project folder
    POST /predict  {"texts": ["I was charged a late fee on my credit card ..."]}
    GET  /health   GET /model

Every request is logged (time, model version, predicted product, confidence, route, text length; never the text
itself) to logs/predictions.jsonl, which the monitoring job reads.
"""
from __future__ import annotations

import json, os, sys, time, threading
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from complaintml.registry import Predictor  # noqa: E402
from complaintml.config import ROOT  # noqa: E402

MAX_TEXTS, MAX_CHARS, MIN_CHARS = 64, 20_000, 20
LOG = os.environ.get("PREDICTION_LOG", os.path.join(ROOT, "logs", "predictions.jsonl"))
_lock = threading.Lock()
_predictor: Predictor | None = None


def predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor


class PredictRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_TEXTS)

    @field_validator("texts")
    @classmethod
    def check_lengths(cls, v):
        for i, t in enumerate(v):
            n = len(t.strip())
            if n < MIN_CHARS:
                raise ValueError(f"texts[{i}] is too short to classify ({n} characters; minimum {MIN_CHARS})")
            if len(t) > MAX_CHARS:
                raise ValueError(f"texts[{i}] is too long ({len(t)} characters; maximum {MAX_CHARS})")
        return v


app = FastAPI(title="Complaint router", version="1.0")


@app.get("/health")
def health():
    p = predictor()
    return {"status": "ok", "model": f'{p.card["name"]}/{p.card["version"]}'}


@app.get("/model")
def model_info():
    c = predictor().card
    return {k: c[k] for k in ("name", "version", "kind", "labels", "route_threshold", "temperature", "metrics",
                              "trained_on") if k in c}


@app.post("/predict")
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    p = predictor()
    try:
        out = p.predict(req.texts)
    except Exception as e:                      # never leak a stack trace to the caller
        raise HTTPException(status_code=500, detail=f"prediction failed: {type(e).__name__}")
    ms = (time.perf_counter() - t0) * 1000
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with _lock, open(LOG, "a", encoding="utf-8") as f:
        for t, o in zip(req.texts, out):
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": p.card["version"],
                                "product": o["product"], "confidence": o["confidence"], "route": o["route"],
                                "chars": len(t), "latency_ms": round(ms / len(out), 2)}) + "\n")
    return {"model": f'{p.card["name"]}/{p.card["version"]}', "results": out}
