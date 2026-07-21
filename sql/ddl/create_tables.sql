-- Warehouse DDL for the fraud detection reporting layer.
-- Matches the CSV exports in artifacts/powerbi/ one to one, so the same
-- Power BI model works from CSV during development and from the warehouse
-- in production.

CREATE TABLE IF NOT EXISTS fact_scores (
    txn_id          BIGINT PRIMARY KEY,
    ts              TIMESTAMP NOT NULL,
    day             INT NOT NULL,
    customer_id     BIGINT NOT NULL,
    category_id     INT NOT NULL,
    amount          NUMERIC(12, 2) NOT NULL,
    is_fraud        SMALLINT NOT NULL,
    score           DOUBLE PRECISION NOT NULL,
    flagged         BOOLEAN NOT NULL,
    window          VARCHAR(16) NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_fact_scores_day ON fact_scores (day);
CREATE INDEX IF NOT EXISTS ix_fact_scores_category ON fact_scores (category_id);

CREATE TABLE IF NOT EXISTS fact_daily_summary (
    window              VARCHAR(16) NOT NULL,
    day                 INT NOT NULL,
    n_txns              INT NOT NULL,
    n_fraud             INT NOT NULL,
    n_flagged           INT NOT NULL,
    fraud_amount_usd    NUMERIC(14, 2) NOT NULL,
    flagged_amount_usd  NUMERIC(14, 2) NOT NULL,
    PRIMARY KEY (window, day)
);

CREATE TABLE IF NOT EXISTS dim_category (
    category_id INT PRIMARY KEY,
    category    VARCHAR(32) NOT NULL,
    train_risk  DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS dim_threshold (
    threshold           DOUBLE PRECISION NOT NULL,
    total_cost_usd      NUMERIC(14, 2) NOT NULL,
    review_cost_usd     NUMERIC(14, 2) NOT NULL,
    missed_fraud_usd    NUMERIC(14, 2) NOT NULL,
    n_flagged           INT NOT NULL,
    n_false_positives   INT NOT NULL,
    n_missed_fraud      INT NOT NULL,
    precision           DOUBLE PRECISION NOT NULL,
    recall              DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS drift_history (
    window  VARCHAR(16) NOT NULL,
    feature VARCHAR(64) NOT NULL,
    psi     DOUBLE PRECISION NOT NULL,
    status  VARCHAR(16) NOT NULL,
    PRIMARY KEY (window, feature)
);
