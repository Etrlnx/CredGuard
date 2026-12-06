-- core -> features.transaction_features: one row per transaction, using only what was known at its time.
-- Card features look at the card's earlier transactions only. Fraud labels are used only once they are
-- 30 days old (chargebacks arrive late), and only for the category / merchant risk rates.
-- Computed over train and test together, in time order, the way history would build up in production.
SET LOCAL work_mem = '256MB';  -- the window sorts fit in memory instead of spilling to disk

CREATE SCHEMA IF NOT EXISTS features;
DROP TABLE IF EXISTS features.transaction_features;

CREATE TABLE features.transaction_features AS
WITH base AS (
    SELECT t.trans_num, t.cc_num, t.merchant_id, t.trans_ts, t.category, t.is_fraud, t.split,
           t.amt::float8 AS amt,
           ln(t.amt::float8) AS ln_amt,
           extract(hour FROM t.trans_ts)::int AS hour,
           extract(year FROM age(t.trans_ts, c.dob))::int AS age,
           -- haversine distance, home -> merchant
           6371 * 2 * asin(sqrt(
               power(sin(radians(t.merch_lat - c.lat) / 2), 2)
               + cos(radians(c.lat)) * cos(radians(t.merch_lat))
                 * power(sin(radians(t.merch_long - c.long) / 2), 2))) AS distance_km
    FROM core.transactions t
    JOIN core.customers c USING (cc_num)
),
card AS (
    SELECT b.*,
           row_number() OVER w_card - 1 AS card_txn_index,  -- earlier txns on this card
           extract(epoch FROM trans_ts - lag(trans_ts) OVER w_card) AS secs_since_prev,
           extract(epoch FROM trans_ts - first_value(trans_ts) OVER w_card) / 86400 AS card_age_days,
           count(*) OVER w_1h - 1 AS txn_count_1h,           -- "- 1" / "- amt": exclude the current txn
           count(*) OVER w_24h - 1 AS txn_count_24h,
           sum(amt) OVER w_24h - amt AS amt_sum_24h,
           count(*) FILTER (WHERE amt >= 250) OVER w_24h - (amt >= 250)::int AS high_amt_count_24h,
           avg(ln_amt) OVER w_prior AS prior_ln_mean,
           stddev_samp(ln_amt) OVER w_prior AS prior_ln_std,
           count(*) OVER (PARTITION BY cc_num, category ORDER BY trans_ts, trans_num
                          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior_in_category,
           count(*) OVER (PARTITION BY cc_num, hour ORDER BY trans_ts, trans_num
                          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prior_in_hour,
           row_number() OVER (PARTITION BY cc_num, merchant_id ORDER BY trans_ts, trans_num) AS merchant_visit
    FROM base b
    WINDOW w_card  AS (PARTITION BY cc_num ORDER BY trans_ts, trans_num),
           w_prior AS (w_card ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
           w_1h    AS (PARTITION BY cc_num ORDER BY trans_ts RANGE BETWEEN '1 hour' PRECEDING AND CURRENT ROW),
           w_24h   AS (PARTITION BY cc_num ORDER BY trans_ts RANGE BETWEEN '24 hours' PRECEDING AND CURRENT ROW)
),
labels AS (  -- fraud counts from transactions at least 30 days older than this one
    SELECT c.*,
           coalesce(sum(is_fraud) OVER w_all, 0) AS all_f, count(*) OVER w_all AS all_n,
           coalesce(sum(is_fraud) OVER w_cat, 0) AS cat_f, count(*) OVER w_cat AS cat_n,
           coalesce(sum(is_fraud) OVER w_mer, 0) AS mer_f, count(*) OVER w_mer AS mer_n
    FROM card c
    WINDOW w_all AS (ORDER BY trans_ts RANGE BETWEEN UNBOUNDED PRECEDING AND '30 days' PRECEDING),
           w_cat AS (PARTITION BY category ORDER BY trans_ts RANGE BETWEEN UNBOUNDED PRECEDING AND '30 days' PRECEDING),
           w_mer AS (PARTITION BY merchant_id ORDER BY trans_ts RANGE BETWEEN UNBOUNDED PRECEDING AND '30 days' PRECEDING)
),
risk AS (  -- smoothed: a category with few labelled txns is pulled toward the overall rate (weight of 100 txns)
    SELECT l.*,
           (cat_f + 100 * coalesce(all_f::float8 / nullif(all_n, 0), 0)) / (cat_n + 100) AS category_risk
    FROM labels l
)
SELECT trans_num, cc_num, trans_ts, split, is_fraud,
       -- transaction context
       amt, category, hour,
       (hour >= 22 OR hour < 4)::int AS is_night,
       age, distance_km,
       -- card history and velocity
       card_txn_index,
       least(coalesce(secs_since_prev, 604800), 604800) AS secs_since_prev,  -- capped at 7 days
       txn_count_1h, txn_count_24h, amt_sum_24h,
       CASE WHEN card_txn_index = 0 THEN 0
            ELSE txn_count_24h / (card_txn_index / greatest(card_age_days, 1)) END AS velocity_ratio_24h,
       -- amount vs. the card's own normal (log scale; geometric mean is a median proxy)
       -- z-score needs >= 5 earlier txns (a 2-txn std is near 0 and explodes); clipped to +-10
       CASE WHEN card_txn_index < 5 THEN 0
            ELSE greatest(least(coalesce((ln_amt - prior_ln_mean) / nullif(prior_ln_std, 0), 0), 10), -10) END AS amt_log_z,
       coalesce(amt / exp(prior_ln_mean), 1) AS amt_ratio_gmean,
       -- novelty for this card
       CASE WHEN card_txn_index = 0 THEN 0 ELSE prior_in_category::float8 / card_txn_index END AS card_category_share,
       CASE WHEN card_txn_index = 0 THEN 0 ELSE prior_in_hour::float8 / card_txn_index END AS card_hour_share,
       (merchant_visit = 1)::int AS new_merchant,
       -- compromise state
       high_amt_count_24h,
       -- out-of-time risk (labels at least 30 days old)
       category_risk,
       (mer_f + 100 * category_risk) / (mer_n + 100) AS merchant_risk
FROM risk;

ALTER TABLE features.transaction_features ADD PRIMARY KEY (trans_num);
ANALYZE features.transaction_features;
