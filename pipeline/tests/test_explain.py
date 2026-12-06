"""SHAP contributions add up to the model margin and reason codes pick the right features (toy model, no database)."""
import numpy as np
import pandas as pd

from credguard import explain as E
from credguard import train as T


def toy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"amt": rng.random(300) * 1000, "is_night": rng.integers(0, 2, 300),
                      "category": pd.Categorical(rng.choice(["a", "b", "c"], 300))})
    y = ((X.amt > 700) & (X.is_night == 1) | (X.category == "c")).astype(int)
    return X, T.make_xgb(n_estimators=30, device="cpu").fit(X, y)


def test_shap_rows_sum_to_margin():
    X, model = toy()
    sv = E.shap_values(model, X)
    assert list(sv.columns) == ["amt", "is_night", "category", "base"]
    assert np.allclose(sv.sum(axis=1), model.predict(X, output_margin=True), atol=1e-4)


def test_reason_codes():
    X = pd.DataFrame({"amt": [900.0, 10.0], "is_night": [1, 0], "category": ["c", "a"]})
    sv = pd.DataFrame({"amt": [2.0, -1.0], "is_night": [0.5, -0.2], "category": [-0.1, 0.3], "base": [-5, -5]})
    rc = E.reason_codes(X, sv, top=2)
    assert rc.iloc[0].tolist() == ["amount $900", "night-time purchase (22:00-04:00)"]
    assert rc.iloc[1, 0] == "category a" and pd.isna(rc.iloc[1, 1])  # only one feature pushes the score up


def test_every_model_feature_has_a_reason():
    assert set(E.REASONS) == set(T.MODEL_FEATURES)
