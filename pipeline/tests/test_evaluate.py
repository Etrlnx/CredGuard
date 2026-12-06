"""Metric checks on a hand-built example (no database), plus the rule score and model pipelines on toy rows."""
import numpy as np
import pandas as pd
import pytest

from credguard import train as T
from credguard.evaluate import evaluate, threshold_for_alert_rate


def toy() -> pd.DataFrame:
    # 2 cards x 2 months; fraud rows 0 and 3
    return pd.DataFrame({
        "cc_num": [1, 1, 1, 2, 2, 2],
        "trans_ts": pd.to_datetime(["2020-01-05", "2020-01-06", "2020-02-01", "2020-01-07", "2020-02-02", "2020-02-03"]),
        "amt": [100.0, 10.0, 20.0, 300.0, 30.0, 40.0],
        "is_fraud": [1, 0, 0, 1, 0, 0],
    })


def test_evaluate_matches_hand_counts():
    df = toy()
    score = np.array([0.9, 0.8, 0.1, 0.2, 0.1, 0.1])  # flags rows 0 (fraud) and 1 (genuine) at 0.5
    m = evaluate(df, score, 0.5, fp_cost=5)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["dollar_recall"] == pytest.approx(100 / 400)
    assert m["fp_per_tp"] == 1 and m["alerts_per_1000"] == pytest.approx(1000 / 3)
    # genuine card-months: Jan {card1: declined}, Feb {card1: no, card2: no} -> mean(1.0, 0.0) = 0.5
    assert m["customers_declined_pct"] == pytest.approx(0.5)
    assert m["fraud_amt_caught"] == 100 and m["net_loss_prevented"] == 95


def test_no_alerts_is_safe():
    m = evaluate(toy(), np.zeros(6), 1.0)
    assert m["precision"] == 0 and m["recall"] == 0 and m["fp_per_tp"] == float("inf")


def test_threshold_for_alert_rate():
    score = np.arange(1000) / 1000
    assert (score >= threshold_for_alert_rate(score, 0.01)).sum() == 10


def test_rule_score_points():
    df = pd.DataFrame({"amt": [300.0, 10.0], "is_night": [1, 0], "category": ["shopping_net", "gas_transport"],
                       "high_amt_count_24h": [2, 5]})
    assert T.rule_score(df).tolist() == [4, 1]


@pytest.mark.parametrize("kind", ["lr", "rf"])
def test_models_fit_and_score(kind):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((200, len(T.MODEL_FEATURES) - 1)), columns=[c for c in T.MODEL_FEATURES if c != "category"])
    X["category"] = rng.choice(["a", "b"], 200)
    y = (X.amt > 0.8).astype(int)
    p = T.make_model(kind).fit(X, y).predict_proba(X)[:, 1]
    assert p.shape == (200,) and ((p >= 0) & (p <= 1)).all()
    with pytest.raises(ValueError):
        T.make_model("svm")


def test_xgb_fits_with_native_category():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"amt": rng.random(300), "category": pd.Categorical(rng.choice(["a", "b", "c"], 300))})
    y = ((X.amt > 0.7) | (X.category == "c")).astype(int)
    p = T.make_xgb(n_estimators=20, device="cpu").fit(X, y).predict_proba(X)[:, 1]
    assert p.shape == (300,) and ((p >= 0) & (p <= 1)).all()


def test_smote_fit_drops_class_weights():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((400, len(T.MODEL_FEATURES) - 1)), columns=[c for c in T.MODEL_FEATURES if c != "category"])
    X["category"] = rng.choice(["a", "b"], 400)
    X["is_fraud"] = (X.amt > 0.95).astype(int)
    model = T.fit_smote("lr", X, ratio=0.5)
    assert model.named_steps["clf"].class_weight is None
    assert model.predict_proba(X[T.MODEL_FEATURES]).shape == (400, 2)
