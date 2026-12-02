"""EDA query checks: every grouping must add back up to the totals. Needs a loaded database."""
import pytest
from sqlalchemy.exc import OperationalError

from credguard import eda
from credguard.db import get_engine

TRAIN_ROWS = 1_296_675


@pytest.fixture(scope="module")
def engine():
    eng = get_engine()
    try:
        eng.connect().close()
    except OperationalError:
        pytest.skip("database not reachable")
    return eng


@pytest.mark.parametrize("dim", ["hour", "amount_band", "age_band", "state"])
def test_groups_add_up(engine, dim):
    df = eda.fraud_rate_by(engine, dim)
    assert df.txns.sum() == TRAIN_ROWS
    assert df[dim].is_unique


def test_bursts_cover_every_fraud(engine):
    total_frauds = eda.fraud_rate_by(engine, "gender").frauds.sum()
    bursts = eda.fraud_bursts(engine)
    assert bursts.frauds.sum() == total_frauds
    assert bursts.cc_num.is_unique and (bursts.span_days >= 0).all()


def test_exposure_shares_and_ranks(engine):
    df = eda.exposure_by(engine, "category")
    assert df.share_of_fraud_amt.sum() == pytest.approx(1) and df.share_of_frauds.sum() == pytest.approx(1)
    assert df.rank_by_amt.iloc[0] == 1 and df.fraud_amt.is_monotonic_decreasing


def test_fraud_sequence_matches_bursts(engine):
    seq = eda.fraud_sequence(engine)
    last = seq.groupby("cc_num").last()
    bursts = eda.fraud_bursts(engine).set_index("cc_num")
    assert (last.seq == last.card_frauds).all()  # seq runs 1..n per card
    assert last.cum_amt.sort_index().to_numpy() == pytest.approx(bursts.fraud_amt.sort_index().to_numpy())


def test_unknown_dimension_rejected(engine):
    with pytest.raises(KeyError):
        eda.fraud_rate_by(engine, "1; DROP TABLE core.transactions")
