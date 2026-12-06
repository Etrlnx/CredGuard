-- Batch scores from the frozen decision run (credguard.score). Kept across runs: score.py replaces only the rows it
-- scores. No foreign key to core.transactions, so a re-ingest (which drops core) still works.
CREATE TABLE IF NOT EXISTS core.risk_scores (
    trans_num text PRIMARY KEY,
    run_id    text NOT NULL,              -- MLflow run of the frozen model and policy
    score     double precision NOT NULL,  -- raw XGBoost score (ranking)
    p_fraud   double precision NOT NULL,  -- isotonic-calibrated fraud probability
    action    text NOT NULL CHECK (action IN ('approve', 'step_up', 'decline')),
    reason_1  text,                       -- reason codes, alerts only (step_up / decline)
    reason_2  text,
    reason_3  text,
    scored_at timestamptz NOT NULL DEFAULT now()
);
