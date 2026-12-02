-- raw -> staging: union both files, cast types, clean text, deduplicate on trans_num.
DROP TABLE IF EXISTS staging.transactions;

CREATE TABLE staging.transactions AS
SELECT DISTINCT ON (trans_num)
    trim(trans_num)                              AS trans_num,
    split,
    trans_date_trans_time::timestamp             AS trans_ts,
    unix_time::bigint                            AS unix_time,
    cc_num::bigint                               AS cc_num,
    regexp_replace(trim(merchant), '^fraud_', '') AS merchant_name,  -- generator prefix, not a label
    trim(category)                               AS category,
    amt::numeric(12, 2)                          AS amt,
    trim(first)                                  AS first_name,
    trim(last)                                   AS last_name,
    trim(gender)                                 AS gender,
    trim(street)                                 AS street,
    trim(city)                                   AS city,
    trim(state)                                  AS state,
    lpad(trim(zip), 5, '0')                      AS zip,  -- CSV dropped leading zeros
    lat::double precision                        AS lat,
    long::double precision                       AS long,
    city_pop::integer                            AS city_pop,
    trim(job)                                    AS job,
    dob::date                                    AS dob,
    merch_lat::double precision                  AS merch_lat,
    merch_long::double precision                 AS merch_long,
    is_fraud::smallint                           AS is_fraud
FROM (
    SELECT 'train' AS split, * FROM raw.fraud_train
    UNION ALL
    SELECT 'test', * FROM raw.fraud_test
) r
ORDER BY trans_num, split DESC;  -- on a duplicate, keep the train copy
