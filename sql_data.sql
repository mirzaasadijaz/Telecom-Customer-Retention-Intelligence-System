-- Telco churn: load the CSV and split it into three related tables (MySQL 8).
--
-- Run from the repository root; it is safe to run again:
--   mysql --local-infile=1 -u <user> -p < sql_data.sql
-- The server must allow it too: SET GLOBAL local_infile = 1;
--
-- The script drops and rebuilds only its own tables in telco_project_db.

CREATE DATABASE IF NOT EXISTS telco_project_db;
USE telco_project_db;

DROP VIEW IF EXISTS customer_churn;
DROP TABLE IF EXISTS billing, services, customers, raw_telco_data;

-- 1. Raw data, one column per CSV column -------------------------------------
CREATE TABLE raw_telco_data (
    customer_id       VARCHAR(50)   NOT NULL PRIMARY KEY,
    gender            VARCHAR(10)   NOT NULL,
    senior_citizen    TINYINT       NOT NULL,
    partner           VARCHAR(3)    NOT NULL,
    dependents        VARCHAR(3)    NOT NULL,
    tenure            SMALLINT      NOT NULL,
    phone_service     VARCHAR(3)    NOT NULL,
    multiplelines     VARCHAR(20)   NOT NULL,
    internet_service  VARCHAR(20)   NOT NULL,
    online_security   VARCHAR(20)   NOT NULL,
    online_backup     VARCHAR(20)   NOT NULL,
    device_protection VARCHAR(20)   NOT NULL,
    tech_support      VARCHAR(20)   NOT NULL,
    streaming_tv      VARCHAR(20)   NOT NULL,
    streaming_movies  VARCHAR(20)   NOT NULL,
    contract          VARCHAR(20)   NOT NULL,
    paperless_billing VARCHAR(3)    NOT NULL,
    payment_method    VARCHAR(30)   NOT NULL,
    monthly_charges   DECIMAL(8, 2) NOT NULL,
    total_charges     DECIMAL(10, 2) NULL,  -- blank for customers not billed yet
    churn             VARCHAR(3)    NOT NULL
);

LOAD DATA LOCAL INFILE 'data/telco_customer_churn.csv'
INTO TABLE raw_telco_data
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(customer_id, gender, senior_citizen, partner, dependents, tenure, phone_service,
 multiplelines, internet_service, online_security, online_backup, device_protection,
 tech_support, streaming_tv, streaming_movies, contract, paperless_billing,
 payment_method, monthly_charges, @total_charges, @churn)
SET total_charges = NULLIF(TRIM(@total_charges), ''),
    churn = TRIM(TRAILING '\r' FROM @churn);

-- 2. Customers: who they are and how long they have stayed -------------------
CREATE TABLE customers (
    PRIMARY KEY (customer_id)
) AS
SELECT customer_id, gender, senior_citizen, partner, dependents, tenure
FROM raw_telco_data;

-- 3. Services: what they use -------------------------------------------------
CREATE TABLE services (
    PRIMARY KEY (customer_id)
) AS
SELECT customer_id, phone_service, multiplelines, internet_service, online_security,
       online_backup, device_protection, tech_support, streaming_tv, streaming_movies
FROM raw_telco_data;

ALTER TABLE services
    ADD FOREIGN KEY (customer_id) REFERENCES customers (customer_id);

-- 4. Billing: contract, charges and churn ------------------------------------
CREATE TABLE billing (
    PRIMARY KEY (customer_id)
) AS
SELECT customer_id, contract, paperless_billing, payment_method, monthly_charges,
       total_charges, churn
FROM raw_telco_data;

ALTER TABLE billing
    ADD FOREIGN KEY (customer_id) REFERENCES customers (customer_id);

-- 5. Everything joined again, for Power BI, Tableau or scripts/predict.py -----
CREATE VIEW customer_churn AS
SELECT c.*,
       s.phone_service, s.multiplelines, s.internet_service, s.online_security,
       s.online_backup, s.device_protection, s.tech_support, s.streaming_tv,
       s.streaming_movies,
       b.contract, b.paperless_billing, b.payment_method, b.monthly_charges,
       b.total_charges, b.churn
FROM customers AS c
JOIN services AS s USING (customer_id)
JOIN billing AS b USING (customer_id);

-- 6. Check: expect 7043 customers and a churn rate of 26.54 percent ----------
SELECT COUNT(*) AS customers,
       ROUND(100 * AVG(churn = 'Yes'), 2) AS churn_rate_percent,
       SUM(total_charges IS NULL) AS not_billed_yet
FROM customer_churn;
