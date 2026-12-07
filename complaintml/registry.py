"""A small file-based model registry, and the Predictor that serving, batch scoring and monitoring share.

models/<name>/<version>/
    card.json      labels, temperature, routing threshold, metrics, data fingerprint, training config
    model/         the model itself (a pickled TfidfLogReg, or a Hugging Face model folder)
models/production.json   {"name": ..., "version": ...}: what the API serves
"""
from __future__ import annotations

import hashlib, json, os, pickle, time
import numpy as np

from .config import MODELS
from . import evaluate as E


def file_sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def new_version(name) -> str:
    base = time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(os.path.join(MODELS, name, base), exist_ok=True)
    return base


def save(name, version, kind, model, card: dict):
    d = os.path.join(MODELS, name, version)
    os.makedirs(os.path.join(d, "model"), exist_ok=True)
    if kind == "tfidf":
        pickle.dump(model, open(os.path.join(d, "model", "model.pkl"), "wb"))
    elif kind != "transformer":            # a transformer is saved during training (best checkpoint)
        raise ValueError(kind)
    card = {**card, "name": name, "version": version, "kind": kind}
    json.dump(card, open(os.path.join(d, "card.json"), "w"), indent=2, default=str)
    return d


def promote(name, version):
    json.dump({"name": name, "version": version, "promoted_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(os.path.join(MODELS, "production.json"), "w"), indent=2)


def production() -> tuple[str, str]:
    p = json.load(open(os.path.join(MODELS, "production.json")))
    return p["name"], p["version"]


class Predictor:
    """Loads one registered model; returns calibrated probabilities, the label and the routing decision."""

    def __init__(self, name=None, version=None):
        if name is None:
            name, version = production()
        self.dir = os.path.join(MODELS, name, version)
        self.card = json.load(open(os.path.join(self.dir, "card.json")))
        self.labels = self.card["labels"]
        self.temperature = float(self.card.get("temperature", 1.0))
        self.threshold = float(self.card.get("route_threshold", 1.0))
        self.bias = np.asarray(self.card.get("logit_bias", [0.0] * len(self.labels)), float)
        if self.card["kind"] == "tfidf":
            self.model = pickle.load(open(os.path.join(self.dir, "model", "model.pkl"), "rb"))
        else:
            from .transformer import TransformerClassifier
            device = os.environ.get("COMPLAINT_DEVICE")            # e.g. "cpu" to serve without a GPU
            self.model = TransformerClassifier(len(self.labels), path=os.path.join(self.dir, "model"), device=device)

    def proba(self, texts) -> np.ndarray:
        """Calibrated probabilities: (logits + prior-correction bias) / temperature, softmaxed."""
        return E.apply_temperature(self.model.logits(texts) + self.bias, self.temperature)

    def predict(self, texts, top_k=3) -> list[dict]:
        p = self.proba(texts)
        out = []
        for row in p:
            order = np.argsort(-row)[:top_k]
            conf = float(row[order[0]])
            out.append({"product": self.labels[order[0]], "confidence": round(conf, 4),
                        "route": "auto" if conf >= self.threshold else "human_review",
                        "top": [{"product": self.labels[j], "probability": round(float(row[j]), 4)} for j in order]})
        return out
