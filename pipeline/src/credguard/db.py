"""Database access: SQLAlchemy engine from infra/.env and a .sql file runner."""
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parents[3]
SQL_DIR = ROOT / "pipeline" / "sql"


def get_engine() -> Engine:
    """Build a Postgres engine from the credentials in infra/.env."""
    load_dotenv(ROOT / "infra" / ".env")
    url = URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.environ["POSTGRES_DB"],
    )
    return create_engine(url, connect_args={"connect_timeout": 5})  # fail fast if the DB is down


def run_sql(engine: Engine, name: str) -> None:
    """Run every statement in pipeline/sql/<name> in one transaction."""
    sql = (SQL_DIR / name).read_text(encoding="utf-8")
    with engine.begin() as conn, conn.connection.cursor() as cur:
        cur.execute(sql)  # no params, so psycopg allows multiple statements
