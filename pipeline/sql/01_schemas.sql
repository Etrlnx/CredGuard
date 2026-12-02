-- Schemas and raw landing tables. Raw tables mirror the CSVs column for column, all text.
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS core;

CREATE TABLE IF NOT EXISTS raw.fraud_train (
    row_id                text,  -- unnamed pandas index column in the CSV
    trans_date_trans_time text,
    cc_num                text,
    merchant              text,
    category              text,
    amt                   text,
    first                 text,
    last                  text,
    gender                text,
    street                text,
    city                  text,
    state                 text,
    zip                   text,
    lat                   text,
    long                  text,
    city_pop              text,
    job                   text,
    dob                   text,
    trans_num             text,
    unix_time             text,
    merch_lat             text,
    merch_long            text,
    is_fraud              text
);

CREATE TABLE IF NOT EXISTS raw.fraud_test (LIKE raw.fraud_train);
