"""Batch scoring (Phase 9): the frozen model and policy score transactions into core.risk_scores, with reason codes
for every alert. Run: python -m credguard.score [--datasets test]"""
import argparse

import pandas as pd
from sqlalchemy import Engine

from credguard import decide as D
from credguard import explain as E
from credguard import features as F
from credguard.db import get_engine, run_sql

ACTION_NAMES = {D.APPROVE: "approve", D.STEP_UP: "step_up", D.DECLINE: "decline"}
COLUMNS = ["trans_num", "score", "p_fraud", "action", "reason_1", "reason_2", "reason_3"]


def score(df: pd.DataFrame, model, policy: dict) -> pd.DataFrame:
    """Per txn: raw score, calibrated p, action under the recommended policy, and reason codes for alerts only."""
    X = df[policy["features"]]
    s = model.predict_proba(X)[:, 1]
    act = D.actions(policy, policy["model"], policy["recommended"], s, df.amt)
    alert = act != D.APPROVE
    out = pd.DataFrame({"trans_num": df.trans_num, "score": s,
                        "p_fraud": D.calibrate(s, policy["calibration"][policy["model"]]),
                        "action": pd.Series(act, index=df.index).map(ACTION_NAMES)})
    return out.join(E.reason_codes(X[alert], E.shap_values(model, X[alert])))[COLUMNS]


def write(engine: Engine, scored: pd.DataFrame, run_id: str) -> None:
    """Replace these txns' rows in core.risk_scores (rows for other txns stay), loading with COPY."""
    run_sql(engine, "05_risk_scores.sql")
    rows = scored.astype(object).where(scored.notna(), None).itertuples(index=False)
    with engine.begin() as conn, conn.connection.cursor() as cur:
        cur.execute("CREATE TEMP TABLE load (LIKE core.risk_scores INCLUDING DEFAULTS) ON COMMIT DROP")
        with cur.copy(f"COPY load (run_id, {', '.join(COLUMNS)}) FROM STDIN") as copy:
            for row in rows:
                copy.write_row((run_id, *row))
        cur.execute("DELETE FROM core.risk_scores r USING load l WHERE r.trans_num = l.trans_num")
        cur.execute("INSERT INTO core.risk_scores SELECT * FROM load")


def main() -> None:
    """CLI: score the chosen datasets (default: test, the out-of-time period) and print the action mix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["test"], choices=["train", "valid", "test"],
                        help="train rows are in-sample for the model; test is the realistic 'new data' case")
    args = parser.parse_args()
    engine = get_engine()
    model, policy, run_id = D.load_frozen()
    scored = score(F.load(engine, tuple(args.datasets)), model, policy)
    write(engine, scored, run_id)
    print(f"run {run_id[:8]}, policy {policy['recommended']}: {len(scored):,} txns written to core.risk_scores")
    print(scored.action.value_counts().to_string())


if __name__ == "__main__":
    main()
