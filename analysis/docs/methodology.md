# Methodology

How CredGuard goes from raw transactions to an approve / step-up / decline decision with reasons. Numbers come from the notebooks named in each section.

## 1. Data and split

- Sparkov synthetic card transactions, 1.85M rows, 2019-01 to 2020-12, fraud rate 0.52% (see `data_dictionary.md`).
- **The split is by date, never random.** A deployed model scores future transactions, so the evaluation does the same.

| Set | Period | Transactions | Fraud rate | Used for |
|---|---|---|---|---|
| train | 2019-01-01 to 2020-03-20 | 1,070,966 | 0.58% | fitting models |
| validation | 2020-03-21 to 2020-06-21 | 225,709 | 0.56% | every choice: features, hyperparameters, thresholds, calibration, SMOTE or not, policy |
| test | 2020-06-21 to 2020-12-31 (fraudTest) | 555,719 | 0.39% | **one** final run, to report |

Test was scored once, after the policy had been frozen and logged in MLflow. Its lower fraud rate makes test metrics look slightly worse than validation; that is expected, not a bug.

## 2. Patterns and exposure (`01_eda`, `02_exposure`, train only)

- Fraud is **0.58% of transactions but 4.4% of dollars** (average fraud about $531).
- **Night** (22:00-03:59) runs 1.4-2.9% fraud vs. about 0.1% in daytime.
- **Amount is bimodal:** $250+ transactions are 3% of volume but hold 98% of fraud dollars; a second, small bump at $10-50 is test charges.
- **Count and dollars rank differently:** `grocery_pos` is #1 by fraud count, #4 by dollars; `shopping_net` holds 43% of fraud dollars.
- **Fraud comes in one burst per compromised card** (76% of cards; 2-19 frauds within about 2 days, about $5.2k per card). Blocking a card after its first fraud would avoid 92% of fraud dollars, so **recent card history** is the key signal.

## 3. Features (`03_features`)

SQL window functions over each card's history (`pipeline/sql/04_features.sql`): velocity, amount relative to the card's own history, time since previous purchase, novelty shares, the **burst count** (earlier $250+ purchases in 24 h) and out-of-time category / merchant fraud rates. Two leakage rules: card features use only earlier transactions, and labels are used only once 30 days old (chargeback delay).

The burst count is the strongest single feature (ROC-AUC 0.92 on validation; fraud rate 0.09% at 0, 60% at 3, 88% at 5+). `new_merchant` and `card_txn_index` stay out of the models because they drift with time. Gender is excluded for fairness.

## 4. Models (`04_baselines`, `05_xgboost`)

| Model | Setup | Validation PR-AUC |
|---|---|---|
| Rules | 0-4 points: amount ≥ $250, night, high-risk category, 2+ earlier $250+ purchases in 24 h; flag at ≥ 3 | 0.557 |
| Logistic Regression | log-transformed, scaled, one-hot category, class weights | 0.787 |
| Random Forest | class weights | 0.966 |
| **XGBoost** | native categorical, `scale_pos_weight`, Optuna (50 trials, TPE) on validation PR-AUC with early stopping | **0.990** |

Imbalance is handled with class weights. **SMOTE** (SMOTENC on training rows only) was tested afterwards and rejected: it lowered PR-AUC for RF and XGBoost and raised the cost of every model's best policy.

PR-AUC compares rankings; accuracy and ROC-AUC are not used (with 0.5% fraud, approving everything is 99.5% accurate).

## 5. Decision layer (`06_decision`)

Each transaction gets one of three actions. Realized cost on labelled data:

| Outcome | Cost |
|---|---|
| Fraud approved | the amount A |
| Fraud stepped up | (1 − s)·A: a step-up stops a share s of fraud |
| Genuine declined | F (support call, lost interchange, churn risk) |
| Genuine stepped up | f (OTP / app push, small annoyance) |
| Fraud declined, genuine approved | 0 |

Assumptions: **F = $25, f = $2, s = 90%**. The data has no friction costs or step-up outcomes, so these are assumptions; a sensitivity analysis covers F $5-100, f $0.50-10, s 50-99%.

Three policies, each tuned per model on validation:

1. **Single threshold** (approve / decline), cheapest cutoff.
2. **Two cutoffs**: step up at score ≥ t1, decline at ≥ t2, grid-searched over 400 × 400 log-spaced alert volumes.
3. **Expected-cost rule**: per transaction, the cheapest action in expectation, using a calibrated fraud probability p: approve costs p·A, step-up (1 − p)·f + p·A·(1 − s), decline (1 − p)·F. Larger amounts are stepped up or declined at lower p.

**Calibration:** XGBoost scores are not probabilities (scores 0.2-0.5 were 5.5% fraud). An isotonic map fitted on validation (chosen over Platt on a time split inside validation) converts scores to p.

**Freezing:** cutoffs, calibration map, costs and the model are logged once to MLflow (experiment `credguard-decision`) before test is scored. `score.py` reads them and never re-tunes. Any model change requires re-running `python -m credguard.decide`.

The recommended policy is picked automatically as the cheapest XGBoost policy on validation: the **expected-cost rule** ($3.8k vs. $4.0k two cutoffs, $6.8k single threshold).

## 6. Explainability (`07_explainability`)

- **SHAP values** come from XGBoost itself (`pred_contribs`, exact TreeSHAP, native categoricals), in log-odds; each row adds up to the model's raw score.
- **Global:** amount, category, burst count and night move predictions most; on frauds the burst count leads. Category works with amount: it pulls large-ticket categories down (large purchases are normal there) and lifts `gas_transport` and `grocery_pos` frauds.
- **Reason codes:** every alert gets the three features that pushed its score up most, written from the transaction's own values (e.g. "4 other $250+ purchases on the card in the last 24 h"). Alerts led by the burst count are 93% fraud; alerts led by amount alone, 46%. 90% of false declines are amount-led, so an amount-only alert is the one worth a second look.

## 7. Scoring (`score.py`)

`python -m credguard.score` loads the latest frozen run, scores the chosen datasets (default: test), applies the recommended policy, computes reason codes for alerts and writes `core.risk_scores`. Re-scoring the test set reproduces the frozen test result exactly ($9,771 total cost).

## 8. Reproducibility

- Seeds are fixed (Optuna TPE seed 0, model `random_state` 0), but results differ slightly between CPU and GPU (`XGB_DEVICE=cuda`) runs and between machines, because tree sums are computed in a different order. Cutoffs are placed halfway between neighbouring scores so tiny float differences don't flip decisions.
- `mlruns/` (MLflow store and Optuna study) is not in the repository; the README Quickstart lists the commands to rebuild it.
