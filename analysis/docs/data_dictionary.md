# Data Dictionary

All tables live in the PostgreSQL database named by `POSTGRES_DB` in `infra/.env` (container `credguard_db`). `raw` and `staging` are intermediate and rebuilt by `python -m credguard.ingest`; the tables below are the ones the analysis uses.

## Source

[Sparkov credit card transactions](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (synthetic): `fraudTrain.csv` (2019-01-01 to 2020-06-21, 1,296,675 rows) and `fraudTest.csv` (2020-06-21 to 2020-12-31, 555,719 rows). 999 cards, 693 merchants, fraud rate 0.52%.

Cleaning in `staging.transactions`: both files unioned with a `split` column; types cast; the generator prefix `fraud_` stripped from merchant names (it is not a label); ZIPs padded to 5 digits; deduplicated on `trans_num`.

## `core.customers` (one row per card)

| Column | Type | Meaning |
|---|---|---|
| `cc_num` | bigint, PK | Card number (one card per customer in Sparkov) |
| `first_name`, `last_name`, `gender` | text | Cardholder; gender is **not** used as a feature |
| `street`, `city`, `state`, `zip` | text | Home address |
| `lat`, `long` | double | Home location |
| `city_pop` | integer | Population of the home city |
| `job` | text | Occupation |
| `dob` | date | Date of birth |

## `core.merchants`

| Column | Type | Meaning |
|---|---|---|
| `merchant_id` | integer, PK | Surrogate key |
| `merchant_name` | text, unique | Name without the `fraud_` prefix |

## `core.transactions`

| Column | Type | Meaning |
|---|---|---|
| `trans_num` | text, PK | Transaction id |
| `cc_num` | bigint, FK | Card |
| `merchant_id` | integer, FK | Merchant |
| `trans_ts` | timestamp | Transaction time |
| `unix_time` | bigint | Generator's epoch field (kept as loaded) |
| `category` | text | Merchant category (14 values). Kept on the transaction because 7 merchants trade under more than one category |
| `amt` | numeric(12,2) | Amount in dollars |
| `merch_lat`, `merch_long` | double | Merchant location |
| `is_fraud` | smallint | Label (1 = fraud) |
| `split` | text | Source file: `train` (fraudTrain) or `test` (fraudTest) |

## `features.transaction_features` (one row per transaction)

Built by `pipeline/sql/04_features.sql` (`python -m credguard.features`). Every feature uses only what was known at the transaction's time: card features look at the card's **earlier** transactions only, and fraud labels are used only once they are 30 days old (chargeback delay), only for the two risk rates. First-history cases get neutral values (gap 7 days, z 0, ratio 1, shares 0), so there are no NULLs.

| Feature | Meaning |
|---|---|
| `amt` | Amount |
| `category` | Merchant category (native categorical in XGBoost, one-hot in LR) |
| `hour` | Hour of day |
| `is_night` | 1 if 22:00-03:59 |
| `age` | Cardholder age at the transaction |
| `distance_km` | Distance between home and merchant |
| `secs_since_prev` | Seconds since the card's previous transaction (capped at 7 days) |
| `txn_count_1h`, `txn_count_24h` | Earlier transactions on the card in the last 1 h / 24 h |
| `amt_sum_24h` | Dollars spent on the card in the last 24 h (earlier transactions) |
| `velocity_ratio_24h` | 24 h count divided by the card's usual daily rate |
| `amt_log_z` | Amount z-score on log scale vs. the card's history (needs 5+ earlier transactions, clipped to ±10) |
| `amt_ratio_gmean` | Amount divided by the geometric mean of the card's earlier amounts |
| `card_category_share` | Share of the card's earlier transactions in this category |
| `card_hour_share` | Share of the card's earlier transactions at this hour |
| `high_amt_count_24h` | Earlier $250+ transactions on the card in the last 24 h (the burst signal) |
| `category_risk` | Out-of-time category fraud rate (labels 30+ days old), smoothed toward the overall rate |
| `merchant_risk` | Out-of-time merchant fraud rate, smoothed toward its category rate |
| `new_merchant` | 1 if the card has not used this merchant before. In the table, **not** a model feature (drifts like a clock) |
| `card_txn_index` | Running count of the card's transactions. In the table, **not** a model feature (every card starts on 2019-01-01, so it is a clock) |

Also carried: `trans_num`, `cc_num`, `trans_ts`, `split`, `is_fraud`. `credguard.features.load` adds `dataset`: `train` (fraudTrain before 2020-03-21), `valid` (2020-03-21 to 2020-06-21), `test` (fraudTest).

## `core.risk_scores` (one row per scored transaction)

Written by `python -m credguard.score` from the frozen model and policy (latest run of the MLflow experiment `credguard-decision`). Re-scoring replaces only the rows scored.

| Column | Type | Meaning |
|---|---|---|
| `trans_num` | text, PK | Transaction id |
| `run_id` | text | MLflow run holding the model and `policy.json` used |
| `score` | double | Raw XGBoost score (ranking only, not a probability) |
| `p_fraud` | double | Isotonic-calibrated fraud probability |
| `action` | text | `approve`, `step_up` or `decline` under the recommended policy |
| `reason_1` … `reason_3` | text | Plain-language reason codes, the top three features pushing the score up (SHAP). Alerts only; NULL for approvals |
| `scored_at` | timestamptz | When the row was written |
