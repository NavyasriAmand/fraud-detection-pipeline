-- Daily fraud operations summary powering the main Power BI page:
-- volume, flag rate, catch rate, and dollars at risk per day.
SELECT
    s.day,
    s.window,
    s.n_txns,
    s.n_fraud,
    s.n_flagged,
    ROUND(s.n_flagged::NUMERIC / NULLIF(s.n_txns, 0), 4)        AS flag_rate,
    ROUND(caught.n_caught::NUMERIC / NULLIF(s.n_fraud, 0), 4)   AS catch_rate,
    s.fraud_amount_usd,
    caught.caught_amount_usd,
    s.fraud_amount_usd - caught.caught_amount_usd               AS missed_amount_usd
FROM fact_daily_summary s
LEFT JOIN (
    SELECT day, window,
           COUNT(*)                                             AS n_caught,
           COALESCE(SUM(amount), 0)                             AS caught_amount_usd
    FROM fact_scores
    WHERE is_fraud = 1 AND flagged
    GROUP BY day, window
) caught USING (day, window)
ORDER BY s.day;
