"""Build features.transaction_features and load it with a date-based train / valid / test split.
Run: python -m credguard.features"""
import pandas as pd
from sqlalchemy import Engine, text

from credguard.db import get_engine, run_sql

# fraudTrain ends 2020-06-21; its last 3 months are validation. fraudTest (split = 'test') is test.
VALID_START = pd.Timestamp("2020-03-21")

CATEGORICAL = ["category"]
# card_txn_index is kept in the table but not used as a feature: every card's history starts on
# 2019-01-01, so it acts as a clock (higher in later periods) and would not transfer to test.
NUMERIC = [
    "amt", "hour", "is_night", "age", "distance_km",
    "secs_since_prev", "txn_count_1h", "txn_count_24h", "amt_sum_24h", "velocity_ratio_24h",
    "amt_log_z", "amt_ratio_gmean",
    "card_category_share", "card_hour_share", "new_merchant",
    "high_amt_count_24h",
    "category_risk", "merchant_risk",
]
FEATURES = NUMERIC + CATEGORICAL

_DATASET = "CASE WHEN split = 'test' THEN 'test' WHEN trans_ts >= :valid_start THEN 'valid' ELSE 'train' END"


def build(engine: Engine) -> None:
    """Drop and rebuild features.transaction_features from core."""
    run_sql(engine, "04_features.sql")


def load(engine: Engine, datasets=("train", "valid", "test")) -> pd.DataFrame:
    """Feature rows for the given datasets, with a 'dataset' column, in time order."""
    sql = f"""SELECT * FROM (SELECT f.*, {_DATASET} AS dataset FROM features.transaction_features f) x
              WHERE dataset = ANY(:datasets) ORDER BY trans_ts, trans_num"""
    params = {"valid_start": VALID_START.to_pydatetime(), "datasets": list(datasets)}
    df = pd.read_sql(text(sql), engine, params=params)
    return df.astype({c: float for c in NUMERIC + ["card_txn_index"]} | {"category": "category"})


def summary(engine: Engine) -> pd.DataFrame:
    """Rows, frauds, fraud rate and date range per dataset (computed in SQL, no full load)."""
    sql = f"""SELECT {_DATASET} AS dataset, count(*) AS txns, sum(is_fraud) AS frauds, avg(is_fraud) AS fraud_rate,
                     min(trans_ts) AS first_ts, max(trans_ts) AS last_ts
              FROM features.transaction_features GROUP BY 1 ORDER BY min(trans_ts)"""
    return pd.read_sql(text(sql), engine, params={"valid_start": VALID_START.to_pydatetime()})


def main() -> None:
    """Rebuild the feature table and print the split summary."""
    engine = get_engine()
    build(engine)
    print(summary(engine).to_string(index=False))


if __name__ == "__main__":
    main()
