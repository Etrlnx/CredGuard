"""Explainability (Phase 8): exact TreeSHAP contributions from XGBoost and plain-language reason codes per alert."""
import numpy as np
import pandas as pd
import xgboost as xgb


def _secs(v: float) -> str:
    return f"{v / 60:.0f} min" if v < 3600 else f"{v / 3600:.1f} h" if v < 86400 else f"{v / 86400:.1f} days"


# One phrase per model feature, built from the transaction's value. Neutral wording: a reason only says which
# fact pushed the score up, not which way it differs from normal.
REASONS = {
    "amt": lambda v: f"amount ${v:,.0f}",
    "hour": lambda v: f"purchase at {v:02.0f}:00",
    "is_night": lambda v: "night-time purchase (22:00-04:00)" if v else "daytime purchase",
    "age": lambda v: f"cardholder aged {v:.0f}",
    "distance_km": lambda v: f"merchant {v:,.0f} km from home",
    "secs_since_prev": lambda v: f"{_secs(v)} since the card's previous purchase",
    "txn_count_1h": lambda v: f"{v:.0f} other purchases on the card in the last hour",
    "txn_count_24h": lambda v: f"{v:.0f} other purchases on the card in the last 24 h",
    "amt_sum_24h": lambda v: f"${v:,.0f} spent on the card in the last 24 h",
    "velocity_ratio_24h": lambda v: f"24 h activity {v:.1f}x the card's usual daily rate",
    "amt_log_z": lambda v: f"amount {v:+.1f} std devs from the card's usual (log scale)",
    "amt_ratio_gmean": lambda v: f"amount {v:.1f}x the card's typical purchase",
    "card_category_share": lambda v: f"{v:.0%} of the card's past purchases in this category",
    "card_hour_share": lambda v: f"{v:.0%} of the card's past purchases at this hour",
    "high_amt_count_24h": lambda v: f"{v:.0f} other $250+ purchases on the card in the last 24 h",
    "category_risk": lambda v: f"category fraud rate {v:.2%}",
    "merchant_risk": lambda v: f"merchant fraud rate {v:.2%}",
    "category": lambda v: f"category {v}",
}


def shap_values(model: xgb.XGBClassifier, X: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP contributions in log-odds, computed by XGBoost (native categoricals), plus a 'base' column.
    Each row sums to the model's raw margin."""
    contrib = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
    return pd.DataFrame(contrib, index=X.index, columns=[*X.columns, "base"])


def reason_codes(X: pd.DataFrame, shap: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Per row, the `top` features that pushed the score up most, in plain words (missing when fewer push it up)."""
    vals = shap[X.columns].to_numpy()
    order = np.argsort(-vals, axis=1)[:, :top]
    cols = X.columns
    rows = [[REASONS[cols[j]](X.iat[r, j]) if vals[r, j] > 0 else None for j in order[r]] for r in range(len(X))]
    return pd.DataFrame(rows, index=X.index, columns=[f"reason_{k + 1}" for k in range(top)])
