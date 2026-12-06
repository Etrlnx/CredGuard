"""Phase 5 baselines: an EDA rule score, Logistic Regression and Random Forest with class weights, logged to MLflow.
Run: python -m credguard.train"""
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from credguard import features as F
from credguard.db import ROOT, get_engine
from credguard.evaluate import evaluate, threshold_for_alert_rate

MLRUNS = ROOT / "mlruns"
EXPERIMENT = "credguard-baselines"

# new_merchant drifts like a clock (42% train, 14% valid, 9% test) and removing it changed validation PR-AUC
# by at most 0.002 (Phase 5), so models use every feature except it. It stays in the feature table.
MODEL_FEATURES = [c for c in F.FEATURES if c != "new_merchant"]

# Phases 2-3: these four categories hold 93% of fraud dollars.
RISKY_CATEGORIES = ["shopping_net", "misc_net", "grocery_pos", "shopping_pos"]
RULE_CUTOFF = 3  # flag at >= 3 of 4 rule points
# Long right tails: log1p before scaling for Logistic Regression.
SKEWED = ["amt", "secs_since_prev", "txn_count_1h", "txn_count_24h", "amt_sum_24h", "velocity_ratio_24h",
          "amt_ratio_gmean", "high_amt_count_24h"]


def rule_score(df: pd.DataFrame) -> pd.Series:
    """Rule points (0-4) from the EDA findings, no fitting: $250+, night, risky category, 2+ earlier $250+ txns in 24h."""
    return ((df.amt >= 250).astype(int) + df.is_night.astype(int) + df.category.isin(RISKY_CATEGORIES).astype(int)
            + (df.high_amt_count_24h >= 2).astype(int))


def make_model(kind: str, features=MODEL_FEATURES) -> Pipeline:
    """Unfitted pipeline: 'lr' (log, scale, one-hot) or 'rf' (one-hot), both with balanced class weights."""
    numeric = [c for c in features if c in F.NUMERIC]
    onehot = ("cat", OneHotEncoder(handle_unknown="ignore"), F.CATEGORICAL)
    if kind == "lr":
        skewed = [c for c in numeric if c in SKEWED]
        pre = ColumnTransformer([
            ("log", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), skewed),
            ("num", StandardScaler(), [c for c in numeric if c not in SKEWED]), onehot])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000)
    elif kind == "rf":
        pre = ColumnTransformer([("num", "passthrough", numeric), onehot])
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=50, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=0)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("pre", pre), ("clf", clf)])


def setup_mlflow(experiment: str = EXPERIMENT) -> None:
    """Point MLflow at mlruns/ in the repo root (SQLite store + artifacts) and select the experiment."""
    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(MLRUNS / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(MLRUNS / "artifacts").as_uri())
    mlflow.set_experiment(experiment)


def run_baselines(train: pd.DataFrame, valid: pd.DataFrame, features=MODEL_FEATURES, log: bool = True,
                  tag: str = "") -> tuple[pd.DataFrame, dict]:
    """Fit LR and RF on train, score rules + models on valid at the rules' alert rate; optionally log to MLflow.
    Returns (metrics table, {name: valid scores})."""
    rules = rule_score(valid)
    budget = float((rules >= RULE_CUTOFF).mean())  # every model gets the rules' alert volume
    scores, thresholds, models = {"rules": rules.to_numpy()}, {"rules": RULE_CUTOFF}, {}
    for kind in ("lr", "rf"):
        models[kind] = make_model(kind, features).fit(train[features], train.is_fraud)
        scores[kind] = models[kind].predict_proba(valid[features])[:, 1]
        thresholds[kind] = threshold_for_alert_rate(scores[kind], budget)
    results = pd.DataFrame({k: evaluate(valid, s, thresholds[k]) for k, s in scores.items()}).T
    results.insert(0, "threshold", pd.Series(thresholds))
    if log:
        setup_mlflow()
        dropped = sorted(set(F.FEATURES) - set(features))
        for name, row in results.iterrows():
            with mlflow.start_run(run_name=f"{name}{tag}"):
                mlflow.set_tags({"model": name, "eval_set": "valid", "operating_point": "rules alert rate"})
                mlflow.log_params({"n_features": len(features), "dropped": ",".join(dropped) or "none",
                                   "alert_rate": budget, "valid_start": str(F.VALID_START.date())})
                if name in models:
                    clf = models[name].named_steps["clf"]
                    mlflow.log_params({k: v for k, v in clf.get_params().items()
                                       if k in ("C", "class_weight", "n_estimators", "min_samples_leaf", "max_features")})
                    # skops needs the tree node type allow-listed; safe, as we trained the model ourselves
                    mlflow.sklearn.log_model(models[name], name="model",
                                             skops_trusted_types=["sklearn.tree._tree.Tree"])
                mlflow.log_metrics({k: float(v) for k, v in row.items() if np.isfinite(v)})
    return results, scores


def main() -> None:
    """Load train + valid, run and log the baselines on MODEL_FEATURES, print the validation table."""
    df = F.load(get_engine(), ("train", "valid"))
    results, _ = run_baselines(df[df.dataset == "train"], df[df.dataset == "valid"])
    print(results.to_string(float_format="{:,.4f}".format))


if __name__ == "__main__":
    main()
