"""Load the Sparkov CSVs into raw, then build staging and core. Run: python -m credguard.ingest"""
from pathlib import Path

from sqlalchemy import Engine, text

from credguard.db import ROOT, get_engine, run_sql

DATA_DIR = ROOT / "infra" / "data"
RAW_FILES = {"raw.fraud_train": "fraudTrain.csv", "raw.fraud_test": "fraudTest.csv"}


def load_raw(engine: Engine, data_dir: Path = DATA_DIR) -> dict[str, int]:
    """Truncate and COPY each CSV into its raw table; return row counts per table."""
    counts = {}
    for table, name in RAW_FILES.items():
        with engine.begin() as conn, conn.connection.cursor() as cur, open(data_dir / name, "rb") as f:
            cur.execute(f"TRUNCATE {table}")
            with cur.copy(f"COPY {table} FROM STDIN WITH (FORMAT csv, HEADER true)") as copy:
                while chunk := f.read(1 << 20):
                    copy.write(chunk)
            counts[table] = conn.execute(text(f"SELECT count(*) FROM {table}")).scalar_one()
    return counts


def main() -> None:
    """Run the full ingest: schemas, raw load, staging, core."""
    engine = get_engine()
    run_sql(engine, "01_schemas.sql")
    print("raw:", load_raw(engine))
    run_sql(engine, "02_staging.sql")
    run_sql(engine, "03_core.sql")
    with engine.connect() as conn:
        for t in ("staging.transactions", "core.customers", "core.merchants", "core.transactions"):
            print(f"{t}: {conn.execute(text(f'SELECT count(*) FROM {t}')).scalar_one():,}")


if __name__ == "__main__":
    main()
