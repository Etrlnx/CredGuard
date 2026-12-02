"""EDA queries: fraud rates by dimension, segment risk profiles, and fraud bursts per card."""
import pandas as pd
from sqlalchemy import Engine, text

# SQL expressions over core.transactions t JOIN core.customers c. Bands sort by their label prefix.
DIMENSIONS = {
    "hour": "extract(hour FROM t.trans_ts)::int",
    "weekday": "to_char(t.trans_ts, 'ID-Dy')",  # 1-Mon .. 7-Sun
    "month": "to_char(t.trans_ts, 'YYYY-MM')",
    "category": "t.category",
    "amount_band": """CASE WHEN t.amt < 10 THEN '1: <10' WHEN t.amt < 50 THEN '2: 10-50'
        WHEN t.amt < 100 THEN '3: 50-100' WHEN t.amt < 250 THEN '4: 100-250'
        WHEN t.amt < 500 THEN '5: 250-500' WHEN t.amt < 1000 THEN '6: 500-1k' ELSE '7: 1k+' END""",
    "age_band": """CASE WHEN age < 25 THEN '1: <25' WHEN age < 35 THEN '2: 25-34'
        WHEN age < 50 THEN '3: 35-49' WHEN age < 65 THEN '4: 50-64' ELSE '5: 65+' END""",
    "hour_band": "lpad((extract(hour FROM t.trans_ts)::int / 6 * 6)::text, 2, '0') || 'h'",
    "state": "c.state",
    "gender": "c.gender",
    "city_size": """CASE WHEN c.city_pop < 1000 THEN '1: <1k' WHEN c.city_pop < 10000 THEN '2: 1k-10k'
        WHEN c.city_pop < 100000 THEN '3: 10k-100k' ELSE '4: 100k+' END""",
}

# age is computed once so the age_band expression can reuse it.
_BASE = """
    FROM core.transactions t
    JOIN core.customers c USING (cc_num)
    CROSS JOIN LATERAL (SELECT extract(year FROM age(t.trans_ts, c.dob))::int AS age) a
    WHERE t.split = ANY(:splits)
"""


def fraud_rate_by(engine: Engine, *dims: str, splits=("train",)) -> pd.DataFrame:
    """Transactions, frauds, fraud rate and dollars grouped by one or more DIMENSIONS."""
    cols = ", ".join(f"{DIMENSIONS[d]} AS {d}" for d in dims)  # KeyError on unknown dims: no raw SQL in
    sql = f"""
        SELECT {cols},
               count(*) AS txns,
               sum(t.is_fraud) AS frauds,
               avg(t.is_fraud) AS fraud_rate,
               sum(t.amt) AS amt,
               sum(t.amt * t.is_fraud) AS fraud_amt
        {_BASE}
        GROUP BY {", ".join(dims)} ORDER BY {", ".join(dims)}"""
    df = pd.read_sql(text(sql), engine, params={"splits": list(splits)})
    return df.astype({"frauds": int, "fraud_rate": float, "amt": float, "fraud_amt": float})


def segment_profile(engine: Engine, min_txns: int = 500, splits=("train",)) -> pd.DataFrame:
    """Category x hour band x amount band segments with at least min_txns rows, riskiest first."""
    df = fraud_rate_by(engine, "category", "hour_band", "amount_band", splits=splits)
    df["share_of_fraud_amt"] = df.fraud_amt / df.fraud_amt.sum()  # share of all fraud $, before filtering
    df = df[df.txns >= min_txns]  # tiny segments have noisy rates
    return df.sort_values("fraud_rate", ascending=False, ignore_index=True)


def exposure_by(engine: Engine, *dims: str, splits=("train",)) -> pd.DataFrame:
    """fraud_rate_by plus dollar exposure: shares, average loss, loss rate in bps, ranks by $ and by count."""
    df = fraud_rate_by(engine, *dims, splits=splits)
    df["share_of_frauds"] = df.frauds / df.frauds.sum()
    df["share_of_fraud_amt"] = df.fraud_amt / df.fraud_amt.sum()
    df["avg_loss"] = df.fraud_amt / df.frauds.where(df.frauds > 0)  # NaN, not inf, for fraud-free groups
    df["loss_bps"] = df.fraud_amt / df.amt * 10_000  # fraud $ per $10k of spend
    df["rank_by_amt"] = df.fraud_amt.rank(ascending=False, method="min").astype(int)
    df["rank_by_count"] = df.frauds.rank(ascending=False, method="min").astype(int)
    return df.sort_values("fraud_amt", ascending=False, ignore_index=True)


def fraud_sequence(engine: Engine, splits=("train",)) -> pd.DataFrame:
    """Every fraud txn with its order on the card (seq), the card's fraud count and cumulative fraud $."""
    sql = """
        SELECT cc_num, trans_ts, category, amt,
               row_number() OVER w AS seq,
               count(*) OVER (PARTITION BY cc_num) AS card_frauds,
               sum(amt) OVER w AS cum_amt
        FROM core.transactions
        WHERE is_fraud = 1 AND split = ANY(:splits)
        WINDOW w AS (PARTITION BY cc_num ORDER BY trans_ts, trans_num)
        ORDER BY cc_num, seq"""
    df = pd.read_sql(text(sql), engine, params={"splits": list(splits)})
    return df.astype({"amt": float, "cum_amt": float})


def fraud_bursts(engine: Engine, splits=("train",)) -> pd.DataFrame:
    """One row per card with fraud: fraud count, $, first/last fraud, span and longest gap between frauds."""
    sql = """
        WITH f AS (
            SELECT cc_num, trans_ts, amt,
                   trans_ts - lag(trans_ts) OVER (PARTITION BY cc_num ORDER BY trans_ts) AS gap
            FROM core.transactions WHERE is_fraud = 1 AND split = ANY(:splits)
        )
        SELECT cc_num,
               count(*) AS frauds,
               sum(amt) AS fraud_amt,
               min(trans_ts) AS first_fraud,
               max(trans_ts) AS last_fraud,
               extract(epoch FROM max(trans_ts) - min(trans_ts)) / 86400 AS span_days,
               coalesce(extract(epoch FROM max(gap)) / 3600, 0) AS max_gap_hours
        FROM f GROUP BY cc_num ORDER BY frauds DESC"""
    df = pd.read_sql(text(sql), engine, params={"splits": list(splits)})
    return df.astype({"fraud_amt": float, "span_days": float, "max_gap_hours": float})
