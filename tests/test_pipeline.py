"""Unit tests on synthetic data: evaluation maths, the baseline model, the registry, the API and batch scoring.
No CFPB data and no GPU needed."""
import json, os, sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from complaintml import evaluate as E, registry as R  # noqa: E402
from complaintml.baseline import TfidfLogReg  # noqa: E402

LABELS = ["Credit card", "Mortgage", "Student loan"]
WORDS = {0: "credit card late fee interest charge statement", 1: "mortgage escrow servicer payment home loan",
         2: "student loan servicer forgiveness repayment plan"}


def corpus(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    filler = "i called the company several times and nobody helped me with this problem".split()
    texts = [" ".join(rng.permutation(WORDS[k].split() + list(rng.choice(filler, 8)))) for k in y]
    return texts, y


# ----------------------------------------------------------------------------- evaluation
def test_metrics_and_bootstrap():
    y = np.array([0, 1, 2, 2, 1, 0])
    m = E.metrics(y, y)
    assert m["accuracy"] == 1 and m["macro_f1"] == 1
    ci = E.bootstrap_ci(y, np.array([0, 1, 2, 1, 1, 0]), n=200)
    assert 0 <= ci["accuracy_ci"][0] <= 5 / 6 <= ci["accuracy_ci"][1] <= 1


def test_paired_difference_sign():
    y = np.zeros(100, int)
    a, b = y.copy(), y.copy()
    b[:20] = 1
    d = E.paired_bootstrap_diff(y, a, b, n=200)
    assert d["diff"] == pytest.approx(0.20) and d["ci"][0] > 0


def test_ece_zero_when_calibrated_and_positive_when_overconfident():
    rng = np.random.default_rng(1)
    n = 20000
    conf = rng.uniform(0.5, 1.0, n)
    correct = rng.uniform(size=n) < conf
    y = np.where(correct, 0, 1)
    probs = np.stack([conf, 1 - conf], 1)
    assert E.ece(probs, y) < 0.02
    over = np.stack([np.minimum(conf + 0.2, 1), 1 - np.minimum(conf + 0.2, 1)], 1)
    assert E.ece(over, y) > 0.1


def test_temperature_recovers_known_scale():
    rng = np.random.default_rng(2)
    true = rng.normal(0, 2, (5000, 3))
    p = np.exp(true) / np.exp(true).sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=r) for r in p])
    t = E.fit_temperature(true * 3, y)          # logits made 3x too sharp
    assert t == pytest.approx(3, rel=0.15)


def test_threshold_reaches_target_on_the_data_it_was_picked_on():
    rng = np.random.default_rng(3)
    conf = rng.uniform(0.34, 1, 5000)
    y = (rng.uniform(size=5000) > conf).astype(int)
    probs = np.stack([conf, 1 - conf], 1)
    t = E.pick_threshold(probs, y, 0.9)
    c = E.coverage_curve(probs, y, [t]).iloc[0]
    assert c.accuracy >= 0.9 and 0 < c.coverage < 1


# ----------------------------------------------------------------------------- monitoring
def test_psi():
    from complaintml.monitor import psi
    a = np.array([50, 30, 20])
    assert psi(a, a * 3) == pytest.approx(0, abs=1e-12)
    assert psi(a, np.array([20, 30, 50])) > 0.2


def test_monitor_alert_rules():
    from complaintml import monitor as M
    base = np.array([500, 300, 200])
    w = pd.DataFrame({"week": pd.date_range("2025-01-06", periods=5, freq="7D"), "n": [1000, 1000, 1000, 1000, 50],
                      "auto_share": [0.8, 0.8, 0.65, 0.8, 0.1], "accuracy": [0.9, 0.85, 0.85, 0.9, 0.5],
                      "oov_share": [0.05, 0.05, 0.05, 0.08, 0.2],
                      "pred_mix": [base, base, base[::-1], base, base]})
    a = M.add_alerts(w, {"pred_mix": base, "auto_share": 0.8, "accuracy": 0.9, "oov_share": 0.05})
    assert a.alert_mix.tolist() == [False, False, True, False, False]
    assert a.alert_auto_share.tolist() == [False, False, True, False, False]
    assert a.alert_accuracy.tolist() == [False, False, True, False, False]     # needs two low weeks in a row
    assert a.alert_oov.tolist() == [False, False, False, True, False]          # last week too small to judge


def test_text_stats():
    from complaintml.monitor import text_stats
    s = text_stats(pd.Series(["XXXX called me on XX/XX/XXXX about zzzzword"]), vocab={"called", "me", "on", "about"})
    # tokens: xxxx called me on xx xx xxxx about zzzzword -> 9, of which 4 redacted, 5 not in the vocabulary
    assert s.redacted_share.iloc[0] == pytest.approx(4 / 9)
    assert s.oov_share.iloc[0] == pytest.approx(5 / 9)


# ----------------------------------------------------------------------------- model, registry, serving
@pytest.fixture(scope="module")
def registered(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    R.MODELS = str(d)
    texts, y = corpus()
    m = TfidfLogReg(C=2.0).fit(texts, y)
    R.save("tfidf_test", "v1", "tfidf", m, {"labels": LABELS, "temperature": 1.0, "route_threshold": 0.6,
                                             "metrics": {"accuracy": 1.0}})
    R.promote("tfidf_test", "v1")
    return d


def test_baseline_learns_the_signal(registered):
    texts, y = corpus(seed=5)
    p = R.Predictor()
    pred = [LABELS.index(r["product"]) for r in p.predict(texts)]
    assert np.mean(np.array(pred) == y) > 0.95


def test_predictor_output_shape(registered):
    r = R.Predictor().predict(["my student loan servicer lost my forgiveness paperwork again"])[0]
    assert r["product"] == "Student loan" and r["route"] in ("auto", "human_review")
    assert len(r["top"]) == 3 and abs(sum(t["probability"] for t in r["top"]) - 1) < 1e-3


def test_api(registered, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "pred.jsonl"))
    sys.modules.pop("serve.app", None)
    import serve.app as A
    A._predictor = None
    c = TestClient(A.app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/predict", json={"texts": ["the mortgage servicer misapplied my escrow payment twice"]})
    assert r.status_code == 200 and r.json()["results"][0]["product"] == "Mortgage"
    assert c.post("/predict", json={"texts": ["too short"]}).status_code == 422
    assert c.post("/predict", json={"texts": []}).status_code == 422
    log = [json.loads(line) for line in open(tmp_path / "pred.jsonl")]
    assert len(log) == 1 and "text" not in log[0] and log[0]["chars"] > 20


def test_batch_score(registered, tmp_path):
    import serve.batch_score as B
    inp, out = tmp_path / "in.csv", tmp_path / "out.csv"
    pd.DataFrame({"complaint_id": ["1", "2", "3"],
                  "narrative": ["credit card late fee charged on my statement twice", "", "student loan repayment plan wrong"]}
                 ).to_csv(inp, index=False)
    B.main([str(inp), str(out), "--chunksize", "2"])
    o = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(o.complaint_id) == ["1", "2", "3"]
    assert o.loc[1, "reason"] == "too_short" and o.loc[0, "product"] == "Credit card"
