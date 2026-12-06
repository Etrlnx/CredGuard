"""Feature checks: the SQL window features are recomputed independently in pandas for real cards,
risk rates are rechecked for the 30-day label delay, and the date split is checked. Needs features built."""
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError, ProgrammingError

from credguard import features as F
from credguard.db import get_engine

WEEK = 604800


@pytest.fixture(scope="module")
def engine():
    eng = get_engine()
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1 FROM features.transaction_features LIMIT 1"))
    except (OperationalError, ProgrammingError):
        pytest.skip("database or feature table not available")
    return eng


def expected_card_features(tx: pd.DataFrame) -> pd.DataFrame:
    """Recompute card features from the card's raw transactions with plain loops over earlier rows."""
    ts, amt = tx.trans_ts.to_numpy(), tx.amt.to_numpy()
    ln = np.log(amt)
    rows = []
    for i in range(len(tx)):
        lo = np.searchsorted(ts, ts[i] - np.timedelta64(24, "h"), side="left")  # earlier rows within 24h
        z = 0.0
        if i >= 5:
            z = float(np.clip((ln[i] - ln[:i].mean()) / ln[:i].std(ddof=1), -10, 10))
        rows.append({
            "secs_since_prev": WEEK if i == 0 else min((ts[i] - ts[i - 1]) / np.timedelta64(1, "s"), WEEK),
            "txn_count_24h": i - lo,
            "amt_sum_24h": amt[lo:i].sum(),
            "high_amt_count_24h": int((amt[lo:i] >= 250).sum()),
            "amt_log_z": z,
            "card_category_share": 0 if i == 0 else (tx.category.iloc[:i] == tx.category.iloc[i]).mean(),
            "new_merchant": int(tx.merchant_id.iloc[i] not in set(tx.merchant_id.iloc[:i])),
        })
    return pd.DataFrame(rows, index=tx.trans_num)


@pytest.mark.parametrize("has_fraud", [1, 0])
def test_card_features_match_recomputation(engine, has_fraud):
    with engine.connect() as conn:
        cc = conn.execute(text("""SELECT cc_num FROM core.transactions GROUP BY cc_num
                                  HAVING max(is_fraud) = :f AND count(DISTINCT trans_ts) = count(*)
                                  ORDER BY cc_num LIMIT 1"""), {"f": has_fraud}).scalar_one()
    params = {"cc": cc}
    tx = pd.read_sql(text("""SELECT trans_num, trans_ts, amt::float8 AS amt, category, merchant_id
                             FROM core.transactions WHERE cc_num = :cc ORDER BY trans_ts, trans_num"""), engine, params=params)
    got = pd.read_sql(text("SELECT * FROM features.transaction_features WHERE cc_num = :cc"), engine,
                      params=params).set_index("trans_num")
    want = expected_card_features(tx)
    got = got.loc[want.index, want.columns].astype(float)
    pd.testing.assert_frame_equal(got, want.astype(float), check_exact=False, rtol=1e-6, atol=1e-9)


def test_category_risk_uses_only_labels_30_days_old(engine):
    rows = pd.read_sql(text("""SELECT trans_ts, category, category_risk FROM features.transaction_features
                               WHERE trans_ts > '2019-03-01' ORDER BY trans_num LIMIT 3"""), engine)
    with engine.connect() as conn:
        for r in rows.itertuples():
            cutoff = r.trans_ts - pd.Timedelta(days=30)
            all_f, all_n, cat_f, cat_n = conn.execute(text("""
                SELECT sum(is_fraud), count(*),
                       coalesce(sum(is_fraud) FILTER (WHERE category = :cat), 0), count(*) FILTER (WHERE category = :cat)
                FROM core.transactions WHERE trans_ts <= :cutoff"""),
                {"cat": r.category, "cutoff": cutoff.to_pydatetime()}).one()
            assert r.category_risk == pytest.approx((cat_f + 100 * all_f / all_n) / (cat_n + 100))


def test_split_is_by_date(engine):
    s = F.summary(engine).set_index("dataset")
    assert list(s.index) == ["train", "valid", "test"]
    assert s.loc["train", "last_ts"] < F.VALID_START <= s.loc["valid", "first_ts"]
    assert s.loc["valid", "last_ts"] < s.loc["test", "first_ts"]
    with engine.connect() as conn:
        assert s.txns.sum() == conn.execute(text("SELECT count(*) FROM core.transactions")).scalar_one()
