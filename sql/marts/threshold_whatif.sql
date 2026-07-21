-- What-if analysis: how flag volume and caught dollars move if the
-- operating threshold shifts. Drives the threshold sensitivity visual.
WITH grid AS (
    SELECT generate_series(0.05, 0.95, 0.05) AS t
)
SELECT
    g.t                                                          AS threshold,
    COUNT(*) FILTER (WHERE f.score >= g.t)                       AS n_flagged,
    COUNT(*) FILTER (WHERE f.score >= g.t AND f.is_fraud = 1)    AS n_caught,
    COALESCE(SUM(f.amount) FILTER (
        WHERE f.score >= g.t AND f.is_fraud = 1), 0)             AS caught_amount_usd,
    COALESCE(SUM(f.amount) FILTER (
        WHERE f.score < g.t AND f.is_fraud = 1), 0)              AS missed_amount_usd
FROM fact_scores f
CROSS JOIN grid g
GROUP BY g.t
ORDER BY g.t;
