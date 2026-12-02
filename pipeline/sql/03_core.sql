-- staging -> core: one row per card, per merchant, per transaction.
-- Category sits on transactions: 7 merchants trade under more than one category.
DROP TABLE IF EXISTS core.transactions;
DROP TABLE IF EXISTS core.merchants;
DROP TABLE IF EXISTS core.customers;

CREATE TABLE core.customers (
    cc_num     bigint PRIMARY KEY,
    first_name text NOT NULL,
    last_name  text NOT NULL,
    gender     text NOT NULL,
    street     text NOT NULL,
    city       text NOT NULL,
    state      text NOT NULL,
    zip        text NOT NULL,
    lat        double precision NOT NULL,
    long       double precision NOT NULL,
    city_pop   integer NOT NULL,
    job        text NOT NULL,
    dob        date NOT NULL
);

INSERT INTO core.customers
SELECT DISTINCT ON (cc_num)
    cc_num, first_name, last_name, gender, street, city, state, zip,
    lat, long, city_pop, job, dob
FROM staging.transactions
ORDER BY cc_num, trans_ts DESC;  -- profiles are constant per card; latest wins if not

CREATE TABLE core.merchants (
    merchant_id   integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    merchant_name text NOT NULL UNIQUE
);

INSERT INTO core.merchants (merchant_name)
SELECT DISTINCT merchant_name FROM staging.transactions ORDER BY merchant_name;

CREATE TABLE core.transactions (
    trans_num   text PRIMARY KEY,
    cc_num      bigint NOT NULL REFERENCES core.customers,
    merchant_id integer NOT NULL REFERENCES core.merchants,
    trans_ts    timestamp NOT NULL,
    unix_time   bigint NOT NULL,
    category    text NOT NULL,
    amt         numeric(12, 2) NOT NULL CHECK (amt > 0),
    merch_lat   double precision NOT NULL,
    merch_long  double precision NOT NULL,
    is_fraud    smallint NOT NULL CHECK (is_fraud IN (0, 1)),
    split       text NOT NULL CHECK (split IN ('train', 'test'))
);

INSERT INTO core.transactions
SELECT s.trans_num, s.cc_num, m.merchant_id, s.trans_ts, s.unix_time, s.category,
       s.amt, s.merch_lat, s.merch_long, s.is_fraud, s.split
FROM staging.transactions s
JOIN core.merchants m USING (merchant_name);
