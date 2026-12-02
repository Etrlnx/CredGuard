"""Post-load checks on the raw, staging and core tables. Needs a loaded database (run ingest first)."""
import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from credguard.db import get_engine

TRAIN_ROWS, TEST_ROWS = 1_296_675, 555_719  # Sparkov fraudTrain.csv / fraudTest.csv


@pytest.fixture(scope="module")
def q():
    try:
        conn = get_engine().connect()
    except OperationalError:
        pytest.skip("database not reachable")
    yield lambda sql: conn.execute(text(sql)).scalar_one()
    conn.close()


def test_raw_counts_match_csvs(q):
    assert q("SELECT count(*) FROM raw.fraud_train") == TRAIN_ROWS
    assert q("SELECT count(*) FROM raw.fraud_test") == TEST_ROWS


def test_no_rows_lost_between_layers(q):
    total = TRAIN_ROWS + TEST_ROWS
    assert q("SELECT count(*) FROM staging.transactions") == total
    assert q("SELECT count(*) FROM core.transactions") == total
    assert q("SELECT count(*) FILTER (WHERE split = 'train') FROM core.transactions") == TRAIN_ROWS


def test_dimensions(q):
    assert q("SELECT count(*) FROM core.customers") == 999
    assert q("SELECT count(*) FROM core.merchants") == 693
    assert q("SELECT count(*) FROM core.merchants WHERE merchant_name LIKE 'fraud\\_%'") == 0


def test_split_is_date_ordered(q):
    assert q("""SELECT max(trans_ts) FILTER (WHERE split = 'train')
                     < min(trans_ts) FILTER (WHERE split = 'test') FROM core.transactions""")


def test_fraud_is_rare(q):
    assert 0 < q("SELECT avg(is_fraud) FROM core.transactions") < 0.01


def test_zip_codes_padded(q):
    assert q("SELECT count(*) FROM core.customers WHERE length(zip) <> 5") == 0
