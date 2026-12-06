"""score() applies the frozen policy and gives reason codes to alerts only (toy model and policy, no database)."""
import numpy as np
import pandas as pd

from credguard import decide as D
from credguard import score as S
from credguard import train as T


def test_score_actions_and_reasons():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"amt": rng.random(300) * 1000, "is_night": rng.integers(0, 2, 300).astype(float),
                       "category": pd.Categorical(rng.choice(["a", "b"], 300))})
    y = ((df.amt > 700) & (df.is_night == 1)).astype(int)
    df["trans_num"] = [f"t{i}" for i in range(300)]
    model = T.make_xgb(n_estimators=30, device="cpu").fit(df[["amt", "is_night", "category"]], y)
    policy = {"model": "xgb", "recommended": "tiers", "features": ["amt", "is_night", "category"], "costs": D.COSTS,
              "cutoffs": {"xgb": {"t1": 0.3, "t2": 0.7}}, "calibration": {"xgb": {"x": [0, 1], "y": [0, 1]}}}
    out = S.score(df, model, policy)
    assert list(out.columns) == S.COLUMNS and out.trans_num.tolist() == df.trans_num.tolist()
    expected = pd.Series(D.tier_actions(out.score, 0.3, 0.7)).map(S.ACTION_NAMES)
    assert (out.action.to_numpy() == expected.to_numpy()).all() and {"approve", "decline"} <= set(out.action)
    alert = out.action != "approve"
    assert out.loc[alert, "reason_1"].notna().all() and out.loc[~alert, "reason_1"].isna().all()
