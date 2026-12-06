"""Detection and friction metrics for a fraud score: PR-AUC, precision, recall, dollars caught, customer friction."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# Cost of declining a genuine transaction, used only for net_loss_prevented (same as decide.COSTS["F"]).
FP_COST = 25.0


def threshold_for_alert_rate(score, rate: float) -> float:
    """Score cutoff that flags about `rate` of transactions (an alert budget)."""
    return float(np.quantile(score, 1 - rate))


def card_month_rate(df: pd.DataFrame, flag) -> float:
    """Share of genuine card-months with at least one flagged genuine txn, averaged over months."""
    genuine = df.is_fraud.to_numpy() == 0
    g = df[genuine]
    hit = pd.Series(np.asarray(flag)[genuine], index=g.index).groupby([g.cc_num, g.trans_ts.dt.to_period("M")]).any()
    return float(hit.groupby(level=1).mean().mean())


def evaluate(df: pd.DataFrame, score, threshold: float, fp_cost: float = FP_COST) -> dict:
    """PR-AUC of the score plus detection and friction metrics for flag = score >= threshold.
    df needs is_fraud, amt, cc_num and trans_ts."""
    y = df.is_fraud.to_numpy() == 1
    amt = df.amt.to_numpy()
    flag = np.asarray(score) >= threshold
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    caught_amt = float(amt[flag & y].sum())
    return {
        "pr_auc": average_precision_score(y, score),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / y.sum(),
        "dollar_recall": caught_amt / amt[y].sum(),
        "fp_per_tp": fp / tp if tp else float("inf"),
        "alerts_per_1000": 1000 * flag.mean(),
        "customers_declined_pct": card_month_rate(df, flag),
        "fraud_amt_caught": caught_amt,
        "net_loss_prevented": caught_amt - fp_cost * fp,
    }
