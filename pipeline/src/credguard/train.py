"""Models: an EDA rule score, Logistic Regression and Random Forest baselines (Phase 5) and XGBoost tuned with Optuna
(Phase 6), all with class weights, scored on validation and logged to MLflow.
Run: python -m credguard.train baselines | xgb"""
import argparse
import os

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from credguard import features as F
from credguard.db import ROOT, get_engine
from credguard.evaluate import evaluate, threshold_for_alert_rate

MLRUNS = ROOT / "mlruns"
EXPERIMENT = "credguard-baselines"
XGB_EXPERIMENT = "credguard-xgboost"
OPTUNA_DB = MLRUNS / "optuna.db"
STUDY = "xgb-valid-pr-auc"
XGB_DEVICE = os.getenv("XGB_DEVICE", "cpu")  # "cuda" for a GPU: about 8x faster per fit; trees differ slightly
SMOTE_RATIO = 0.1  # Phase 7 comparison: oversample fraud to 10% of genuine (about 1:10 instead of 1:170)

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


def make_xgb(**params) -> XGBClassifier:
    """XGBoost with hist trees and native categorical support (category stays a pandas category); params override."""
    defaults = {"tree_method": "hist", "enable_categorical": True, "eval_metric": "aucpr", "device": XGB_DEVICE,
                "n_jobs": -1, "random_state": 0}
    return XGBClassifier(**defaults | params)


def tune_xgb(train: pd.DataFrame, valid: pd.DataFrame, n_trials: int = 50,
             features=MODEL_FEATURES) -> optuna.Study:
    """Optuna TPE search maximising validation PR-AUC, with early stopping on validation; replaces any earlier study.
    The study is stored in mlruns/optuna.db."""
    ratio = float((train.is_fraud == 0).sum() / train.is_fraud.sum())  # "balanced" weight, about 170

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 100, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, ratio, log=True),
        }
        model = make_xgb(n_estimators=3000, early_stopping_rounds=100, **params)
        model.fit(train[features], train.is_fraud, eval_set=[(valid[features], valid.is_fraud)], verbose=False)
        trial.set_user_attr("n_estimators", model.best_iteration + 1)
        return average_precision_score(valid.is_fraud, model.predict_proba(valid[features])[:, 1])

    storage = f"sqlite:///{OPTUNA_DB.as_posix()}"
    MLRUNS.mkdir(exist_ok=True)
    if STUDY in optuna.get_all_study_names(storage):
        optuna.delete_study(study_name=STUDY, storage=storage)
    study = optuna.create_study(study_name=STUDY, storage=storage, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials)
    return study


def load_study() -> optuna.Study:
    """The stored XGBoost study from mlruns/optuna.db."""
    return optuna.load_study(study_name=STUDY, storage=f"sqlite:///{OPTUNA_DB.as_posix()}")


def best_xgb_params(study: optuna.Study) -> dict:
    """Best trial's params plus its early-stopped tree count."""
    return study.best_params | {"n_estimators": study.best_trial.user_attrs["n_estimators"]}


def run_xgb(train: pd.DataFrame, valid: pd.DataFrame, n_trials: int = 50, log: bool = True,
            features=MODEL_FEATURES) -> tuple[pd.Series, XGBClassifier, optuna.Study]:
    """Tune, refit the best params on train, evaluate on valid at the rules' alert rate; optionally log to MLflow.
    Returns (metrics, fitted model, study)."""
    study = tune_xgb(train, valid, n_trials, features)
    params = best_xgb_params(study)
    model = make_xgb(**params).fit(train[features], train.is_fraud)
    score = model.predict_proba(valid[features])[:, 1]
    budget = float((rule_score(valid) >= RULE_CUTOFF).mean())
    threshold = threshold_for_alert_rate(score, budget)
    metrics = pd.Series({"threshold": threshold, **evaluate(valid, score, threshold)})
    if log:
        setup_mlflow(XGB_EXPERIMENT)
        with mlflow.start_run(run_name="xgb"):
            mlflow.set_tags({"model": "xgb", "eval_set": "valid", "operating_point": "rules alert rate",
                             "device": XGB_DEVICE})
            mlflow.log_params(params | {"n_features": len(features), "n_trials": n_trials, "alert_rate": budget,
                                        "valid_start": str(F.VALID_START.date())})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if np.isfinite(v)})
            mlflow.log_table(study.trials_dataframe(attrs=("number", "value", "params", "user_attrs")),
                             "optuna_trials.json")
            mlflow.xgboost.log_model(model, name="model")
    return metrics, model, study


def fit_smote(kind: str, train: pd.DataFrame, features=MODEL_FEATURES, ratio: float = SMOTE_RATIO):
    """Fit 'lr', 'rf' or 'xgb' (tuned params) on SMOTENC-oversampled training rows, class weights switched off."""
    X, y = SMOTENC(categorical_features=F.CATEGORICAL, sampling_strategy=ratio, random_state=0).fit_resample(
        train[features], train.is_fraud)
    if kind == "xgb":
        X = X.astype({c: train[c].dtype for c in F.CATEGORICAL})  # restore the category codes
        return make_xgb(**best_xgb_params(load_study()) | {"scale_pos_weight": 1}).fit(X, y)
    return make_model(kind, features).set_params(clf__class_weight=None).fit(X, y)


def main() -> None:
    """CLI: 'baselines' runs and logs rules/LR/RF; 'xgb' tunes and logs XGBoost. Prints the validation metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["baselines", "xgb"])
    parser.add_argument("--trials", type=int, default=50, help="Optuna trials for xgb")
    args = parser.parse_args()
    df = F.load(get_engine(), ("train", "valid"))
    train, valid = df[df.dataset == "train"], df[df.dataset == "valid"]
    if args.what == "baselines":
        print(run_baselines(train, valid)[0].to_string(float_format="{:,.4f}".format))
    else:
        metrics, _, study = run_xgb(train, valid, args.trials)
        print(f"best params: {best_xgb_params(study)}")
        print(metrics.to_string(float_format="{:,.4f}".format))


if __name__ == "__main__":
    main()
