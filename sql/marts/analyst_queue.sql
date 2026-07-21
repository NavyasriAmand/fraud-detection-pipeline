-- The review queue as an analyst sees it: highest expected loss first.
-- Expected loss ranks a $900 takeover above a $4 card test at equal score.
SELECT
    f.txn_id,
    f.ts,
    c.category,
    f.amount,
    f.score,
    ROUND((f.score * f.amount)::NUMERIC, 2) AS expected_loss_usd
FROM fact_scores f
JOIN dim_category c USING (category_id)
WHERE f.flagged
ORDER BY expected_loss_usd DESC
LIMIT 500;
