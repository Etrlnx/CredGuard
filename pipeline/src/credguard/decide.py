"""Decision layer (Phase 7): dollar costs for approve / step-up / decline, policies tuned on validation, frozen in MLflow
and reported once on test. Run: python -m credguard.decide"""
from contextlib import nullcontext

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

from credguard import features as F
from credguard import train as T
from credguard.db import get_engine
from credguard.evaluate import card_month_rate

DECISION_EXPERIMENT = "credguard-decision"
# Assumptions: the data has no friction costs or step-up outcomes. 06_decision tests how much they matter.
COSTS = {"F": 25.0,  # declining a genuine txn: support call, lost interchange, churn risk
         "f": 2.0,   # step-up (OTP / app push) on a genuine txn: message cost plus a small annoyance
         "s": 0.9}   # share of fraud a step-up stops (the fraudster rarely holds the owner's phone)
APPROVE, STEP_UP, DECLINE = 0, 1, 2
POLICIES = ("threshold", "tiers", "expected_cost")


def realized_cost(y, amt, action, costs=COSTS) -> tuple[float, float]:
    """(fraud loss, friction cost) on labelled txns: approved fraud loses A, stepped-up fraud (1 - s)·A,
    a genuine decline costs F and a genuine step-up f."""
    y, amt, action = np.asarray(y) == 1, np.asarray(amt, float), np.asarray(action)
    loss = amt[y & (action == APPROVE)].sum() + (1 - costs["s"]) * amt[y & (action == STEP_UP)].sum()
    friction = costs["F"] * (~y & (action == DECLINE)).sum() + costs["f"] * (~y & (action == STEP_UP)).sum()
    return float(loss), float(friction)


def tier_actions(score, t1: float, t2: float) -> np.ndarray:
    """Step up at score >= t1, decline at score >= t2 (t1 <= t2); t1 == t2 is a plain approve / decline threshold."""
    score = np.asarray(score)
    return np.where(score >= t2, DECLINE, np.where(score >= t1, STEP_UP, APPROVE))


def search_cutoffs(y, amt, score, costs=COSTS, n_grid: int = 400) -> dict:
    """Cheapest step-up / decline cutoffs (t1, t2) and cheapest single threshold on labelled data, over a grid of
    score cutoffs at log-spaced alert volumes. Returns {'t1', 't2', 'cost', 'threshold', 'threshold_cost'}."""
    y, amt, score = np.asarray(y) == 1, np.asarray(amt, float), np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    fraud_amt = np.concatenate([[0], np.cumsum(np.where(y, amt, 0)[order])])  # fraud $ among the top k
    genuine = np.concatenate([[0], np.cumsum(~y[order])])                        # genuine txns among the top k
    top = np.unique(np.geomspace(1, len(score), n_grid).astype(int))
    uniq = np.unique(score)
    cuts = np.unique(score[order][top - 1])
    # place each cut halfway to the next lower score, so float noise between runs (GPU vs. CPU, parallel tree sums)
    # can't flip a txn that sits exactly on it; the same txns are flagged on this data
    below = uniq[np.maximum(np.searchsorted(uniq, cuts) - 1, 0)]
    cuts = np.append(np.where(cuts > below, (cuts + below) / 2, cuts), np.inf)  # inf: nobody
    k = len(score) - np.searchsorted(np.sort(score), cuts)  # txns with score >= cut (ties stay together)
    m, d = k[:, None], k[None, :]                              # rows: step-up cut t1, columns: decline cut t2
    cost = (costs["F"] * genuine[d] + costs["f"] * (genuine[m] - genuine[d])
            + (1 - costs["s"]) * (fraud_amt[m] - fraud_amt[d]) + fraud_amt[-1] - fraud_amt[m])
    cost = np.where(cuts[:, None] <= cuts[None, :], cost, np.inf)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    b = np.argmin(np.diag(cost))
    return {"t1": float(cuts[i]), "t2": float(cuts[j]), "cost": float(cost[i, j]),
            "threshold": float(cuts[b]), "threshold_cost": float(cost[b, b])}


def fit_calibration(score, y) -> dict:
    """Isotonic map from score to fraud probability, kept as interpolation points {'x', 'y'} so it fits in JSON."""
    iso = IsotonicRegression(out_of_bounds="clip").fit(score, y)
    return {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def calibrate(score, cal: dict) -> np.ndarray:
    """Fraud probability from a score and a fit_calibration map (same result as the isotonic model's predict)."""
    return np.interp(score, cal["x"], cal["y"])


def expected_cost_actions(p, amt, costs=COSTS) -> np.ndarray:
    """Per txn, the cheapest action in expectation: approve p·A, step-up (1-p)·f + p·A·(1-s), decline (1-p)·F."""
    p, amt = np.asarray(p), np.asarray(amt, float)
    return np.stack([p * amt, (1 - p) * costs["f"] + p * amt * (1 - costs["s"]), (1 - p) * costs["F"]]).argmin(axis=0)


def tune(valid: pd.DataFrame, scores: dict, costs=COSTS) -> dict:
    """The policy to freeze, from validation only: per model the cheapest threshold and cutoffs, and a calibration map."""
    return {"costs": dict(costs),
            "cutoffs": {k: search_cutoffs(valid.is_fraud, valid.amt, s, costs) for k, s in scores.items()},
            "calibration": {k: fit_calibration(s, valid.is_fraud) for k, s in scores.items()}}


def actions(policy: dict, model: str, kind: str, score, amt) -> np.ndarray:
    """Apply one frozen policy kind ('threshold', 'tiers' or 'expected_cost') for one model."""
    c = policy["cutoffs"][model]
    if kind == "threshold":
        return tier_actions(score, c["threshold"], c["threshold"])
    if kind == "tiers":
        return tier_actions(score, c["t1"], c["t2"])
    if kind == "expected_cost":
        return expected_cost_actions(calibrate(score, policy["calibration"][model]), amt, policy["costs"])
    raise ValueError(f"unknown policy kind: {kind}")


def decision_metrics(df: pd.DataFrame, action, costs=COSTS) -> dict:
    """Cost, detection and friction of actions on labelled txns (df needs is_fraud, amt, cc_num, trans_ts)."""
    y, amt, action = df.is_fraud.to_numpy() == 1, df.amt.to_numpy(), np.asarray(action)
    loss, friction = realized_cost(y, amt, action, costs)
    declined, stepped = action == DECLINE, action == STEP_UP
    return {
        "total_cost": loss + friction,
        "fraud_loss": loss,
        "friction_cost": friction,
        "saved_pct": 1 - (loss + friction) / amt[y].sum(),  # vs. approving everything
        "recall": (y & ~(action == APPROVE)).sum() / y.sum(),  # fraud declined or stepped up
        "dollar_stopped": 1 - loss / amt[y].sum(),
        "declines_per_1000": 1000 * declined.mean(),
        "step_ups_per_1000": 1000 * stepped.mean(),
        "decline_precision": (y & declined).sum() / max(declined.sum(), 1),
        "cards_declined_pct": card_month_rate(df, declined),
        "cards_stepped_up_pct": card_month_rate(df, stepped),
    }


def compare(df: pd.DataFrame, scores: dict, policy: dict) -> pd.DataFrame:
    """decision_metrics for every model x policy kind, plus each model's PR-AUC; index (model, policy)."""
    rows = {(m, k): {"pr_auc": average_precision_score(df.is_fraud, s)}
            | decision_metrics(df, actions(policy, m, k, s, df.amt), policy["costs"])
            for m, s in scores.items() for k in POLICIES}
    return pd.DataFrame(rows).T.rename_axis(["model", "policy"])


def fit_models(train: pd.DataFrame, features=T.MODEL_FEATURES) -> dict:
    """LR and RF with the Phase 5 settings and XGBoost with the stored Optuna params, all fitted on train."""
    models = {k: T.make_model(k, features).fit(train[features], train.is_fraud) for k in ("lr", "rf")}
    models["xgb"] = T.make_xgb(**T.best_xgb_params(T.load_study())).fit(train[features], train.is_fraud)
    return models


def score_all(models: dict, df: pd.DataFrame, features=T.MODEL_FEATURES) -> dict:
    """Scores for the rules and each fitted model."""
    return {"rules": T.rule_score(df).to_numpy().astype(float)} | {
        k: m.predict_proba(df[features])[:, 1] for k, m in models.items()}


def run(log: bool = True, costs=COSTS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit on train, tune and freeze the policy on validation (logged before test is scored), then score test once.
    Returns (validation table, test table, policy)."""
    df = F.load(get_engine())
    train, valid, test = (df[df.dataset == d] for d in ("train", "valid", "test"))
    models = fit_models(train)
    sv = score_all(models, valid)
    policy = tune(valid, sv, costs)
    res_valid = compare(valid, sv, policy)
    # the recommended policy for the chosen model (XGBoost, Phase 6) is the cheapest on validation
    policy |= {"model": "xgb", "features": T.MODEL_FEATURES,
               "recommended": res_valid.loc["xgb", "total_cost"].astype(float).idxmin()}
    if log:
        T.setup_mlflow(DECISION_EXPERIMENT)
    with mlflow.start_run(run_name="policy") if log else nullcontext():
        if log:
            mlflow.set_tags({"model": "xgb", "recommended_policy": policy["recommended"], "device": T.XGB_DEVICE})
            mlflow.log_params(costs | {f"xgb_{k}": v for k, v in policy["cutoffs"]["xgb"].items()
                                       if k in ("t1", "t2", "threshold")})
            mlflow.log_dict(policy, "policy.json")
            mlflow.xgboost.log_model(models["xgb"], name="model")
            mlflow.log_table(res_valid.reset_index(), "valid_results.json")
        res_test = compare(test, score_all(models, test), policy)  # the one test run
        if log:
            mlflow.log_table(res_test.reset_index(), "test_results.json")
            for split, res in (("valid", res_valid), ("test", res_test)):
                mlflow.log_metrics({f"{split}_{k}": float(v) for k, v in res.loc[("xgb", policy["recommended"])].items()})
    return res_valid, res_test, policy


def load_frozen() -> tuple:
    """The latest frozen decision run: (XGBoost model on XGB_DEVICE, policy dict, run_id)."""
    T.setup_mlflow(DECISION_EXPERIMENT)
    runs = mlflow.search_runs(experiment_names=[DECISION_EXPERIMENT], order_by=["start_time DESC"], max_results=1)
    if runs.empty:
        raise RuntimeError("no frozen policy: run python -m credguard.decide first")
    run_id = runs.run_id.iloc[0]
    # a model frozen on GPU keeps device=cuda; match this machine so predicting on CPU data doesn't warn
    model = mlflow.xgboost.load_model(f"runs:/{run_id}/model").set_params(device=T.XGB_DEVICE)
    return model, mlflow.artifacts.load_dict(f"runs:/{run_id}/policy.json"), run_id


def main() -> None:
    """CLI: run the decision analysis, log the frozen policy to MLflow and print validation and test tables."""
    res_valid, res_test, policy = run()
    cols = ["total_cost", "saved_pct", "recall", "dollar_stopped", "declines_per_1000", "step_ups_per_1000",
            "cards_declined_pct", "cards_stepped_up_pct"]
    print(f"recommended: xgb / {policy['recommended']}; costs {policy['costs']}")
    for name, res in (("validation", res_valid), ("test", res_test)):
        print(f"\n{name}\n" + res[cols].to_string(float_format="{:,.4f}".format))


if __name__ == "__main__":
    main()
