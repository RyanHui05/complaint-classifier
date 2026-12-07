"""Stages 5-7: train the baseline and the transformer, then compare them on the test months and promote one.

Rules fixed before the test set was scored (docs/PLAN.md):
- every choice (C, prior correction, temperature, routing threshold, the model itself) is made on validation;
- the model with the higher validation macro-F1 is promoted (every product team counts equally);
- the routing threshold is the lowest confidence at which validation complaints sent automatically are 95% right.
"""
from __future__ import annotations

import json, os, time
import numpy as np
import pandas as pd

from .config import PROCESSED, OUTPUTS, MODELS
from . import evaluate as E, registry as R
from .baseline import TfidfLogReg

TARGET_ACC = 0.95
VAL_CKPT = 20_000            # validation complaints used to pick the transformer checkpoint


def _load(split):
    return pd.read_parquet(os.path.join(PROCESSED, f"{split}.parquet"))


def _labels():
    j = json.load(open(os.path.join(PROCESSED, "labels.json")))
    return j["labels"], np.asarray(j["train_prior"])


def _prior_shift(train_y, prior, k):
    """log(true prior / training-sample mix): added to logits to undo the per-class cap."""
    sample = np.bincount(train_y, minlength=k) / len(train_y)
    return np.log(np.clip(prior, 1e-6, None)) - np.log(np.clip(sample, 1e-6, None))


def _calibrate(val_logits, val_y, shift):
    """Choose prior correction on/off by validation macro-F1, then fit a temperature and the routing threshold."""
    f_raw = E.metrics(val_y, val_logits.argmax(1))["macro_f1"]
    f_adj = E.metrics(val_y, (val_logits + shift).argmax(1))["macro_f1"]
    use = bool(f_adj > f_raw)
    lg = val_logits + shift if use else val_logits
    t = E.fit_temperature(lg, val_y)
    p = E.apply_temperature(lg, t)
    thr = E.pick_threshold(p, val_y, TARGET_ACC)
    return {"prior_correction": use, "val_macro_f1_raw": f_raw, "val_macro_f1_prior_corrected": f_adj,
            "temperature": t, "route_threshold": thr}


def _save_logits(name, split, lg):
    os.makedirs(os.path.join(OUTPUTS, "logits"), exist_ok=True)
    np.save(os.path.join(OUTPUTS, "logits", f"{name}_{split}.npy"), lg)


def baseline() -> dict:
    labels, prior = _labels()
    tr, va = _load("train"), _load("val")
    shift = _prior_shift(tr.label.to_numpy(), prior, len(labels))
    grid, best = [], None
    for C in (1.0, 4.0):
        t0 = time.time()
        m = TfidfLogReg(C=C).fit(tr.text.tolist(), tr.label.to_numpy())
        lg = m.logits(va.text.tolist())
        f = max(E.metrics(va.label, lg.argmax(1))["macro_f1"], E.metrics(va.label, (lg + shift).argmax(1))["macro_f1"])
        grid.append({"C": C, "val_macro_f1": f, "minutes": round((time.time() - t0) / 60, 1)})
        print(grid[-1], flush=True)
        if best is None or f > best[0]:
            best = (f, C, m, lg)
    _, C, m, lg = best
    cal = _calibrate(lg, va.label.to_numpy(), shift)
    version = R.new_version("tfidf_logreg")
    card = {"labels": labels, "C": C, "grid": grid, **cal, "prior_shift": shift.tolist(),
            "trained_on": {"rows": len(tr), "from": str(tr.date_received.min().date()),
                           "to": str(tr.date_received.max().date()),
                           "train_sha256": R.file_sha256(os.path.join(PROCESSED, "train.parquet"))},
            "top_terms": m.top_terms(labels)}
    _apply_card_shift(card)
    R.save("tfidf_logreg", version, "tfidf", m, card)
    _save_logits("tfidf_logreg", "val", lg)
    return {"version": version, **{k: card[k] for k in ("C", "grid", "prior_correction", "temperature", "route_threshold")}}


def _apply_card_shift(card):
    """The Predictor applies temperature to raw logits; fold the prior shift in by storing it as `logit_bias`."""
    card["logit_bias"] = card["prior_shift"] if card["prior_correction"] else [0.0] * len(card["labels"])


def transformer(epochs=2) -> dict:
    from .transformer import TransformerClassifier
    labels, prior = _labels()
    tr, va = _load("train"), _load("val")
    vs = va.sample(min(VAL_CKPT, len(va)), random_state=0)
    version = R.new_version("distilroberta")
    out = os.path.join(MODELS, "distilroberta", version, "model")
    os.makedirs(out, exist_ok=True)
    m = TransformerClassifier(len(labels))
    log = open(os.path.join(MODELS, "distilroberta", version, "train_log.jsonl"), "w")

    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    t0 = time.time()
    hist = m.fit(tr.text.tolist(), tr.label.to_numpy(), vs.text.tolist(), vs.label.to_numpy(), epochs=epochs,
                 score=lambda y, p: E.metrics(y, p)["macro_f1"], save_to=out, log=say)
    minutes = round((time.time() - t0) / 60, 1)
    del m                                                          # free the training copy and optimizer state
    import gc, torch
    gc.collect(); torch.cuda.empty_cache()
    best = TransformerClassifier(len(labels), path=out)            # the best checkpoint
    lg = best.logits(va.text.tolist())
    shift = _prior_shift(tr.label.to_numpy(), prior, len(labels))
    cal = _calibrate(lg, va.label.to_numpy(), shift)
    card = {"labels": labels, "base_model": "distilbert/distilroberta-base", "epochs": epochs, "history": hist,
            "train_minutes": minutes, **cal, "prior_shift": shift.tolist(),
            "trained_on": {"rows": len(tr), "from": str(tr.date_received.min().date()),
                           "to": str(tr.date_received.max().date()),
                           "train_sha256": R.file_sha256(os.path.join(PROCESSED, "train.parquet"))}}
    _apply_card_shift(card)
    R.save("distilroberta", version, "transformer", None, card)
    _save_logits("distilroberta", "val", lg)
    return {"version": version, "train_minutes": minutes, **cal, "best_val_ckpt": max(h["val_score"] for h in hist)}


def _latest(name):
    d = os.path.join(MODELS, name)
    vs = sorted(v for v in os.listdir(d) if os.path.exists(os.path.join(d, v, "card.json")))
    return vs[-1]


def latency(pred: R.Predictor, texts, n=200) -> dict:
    """Single-request latency on this machine's CPU path used by serving (one text per call)."""
    times = []
    for t in texts[:n]:
        t0 = time.perf_counter()
        pred.predict([t])
        times.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)), "n": len(times)}


def evaluate_and_select() -> dict:
    labels, _ = _labels()
    va, te = _load("val"), _load("test")
    res, preds = {}, {}
    for name in ("tfidf_logreg", "distilroberta"):
        version = _latest(name)
        p = R.Predictor(name, version)
        t0 = time.time()
        pt = p.proba(te.text.tolist())
        secs = time.time() - t0
        _save_logits(name, "test_proba", pt)
        y = te.label.to_numpy()
        pred = pt.argmax(1)
        preds[name] = pred
        auto = pt.max(1) >= p.threshold
        res[name] = {"version": version, **E.metrics(y, pred), **E.bootstrap_ci(y, pred, n=300),
                     "ece": E.ece(pt, y), "auto_share": float(auto.mean()),
                     "auto_accuracy": float((pred[auto] == y[auto]).mean()),
                     "route_threshold": p.threshold, "val_macro_f1": p.card[
                         "val_macro_f1_prior_corrected" if p.card["prior_correction"] else "val_macro_f1_raw"],
                     "prior_correction": p.card["prior_correction"], "temperature": p.temperature,
                     "test_scoring_seconds": round(secs, 1)}
        E.per_class(y, pred, labels).to_csv(os.path.join(OUTPUTS, f"per_class_{name}.csv"), index=False)
        E.confusion(y, pred, labels).to_csv(os.path.join(OUTPUTS, f"confusion_{name}.csv"))
        E.reliability(pt, y).to_csv(os.path.join(OUTPUTS, f"reliability_{name}.csv"), index=False)
        E.coverage_curve(pt, y).to_csv(os.path.join(OUTPUTS, f"coverage_{name}.csv"), index=False)
        del p
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
    y = te.label.to_numpy()
    res["difference_accuracy_transformer_minus_tfidf"] = E.paired_bootstrap_diff(y, preds["distilroberta"],
                                                                                 preds["tfidf_logreg"], n=300)
    chosen = max(("tfidf_logreg", "distilroberta"), key=lambda n: res[n]["val_macro_f1"])
    res["selected"] = chosen
    res["rule"] = "higher validation macro-F1"
    R.promote(chosen, res[chosen]["version"])
    res["test_rows"] = len(te)
    res["test_period"] = [str(te.date_received.min().date()), str(te.date_received.max().date())]
    json.dump(res, open(os.path.join(OUTPUTS, "test_results.json"), "w"), indent=2)
    return res
