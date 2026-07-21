# ADR 0001: Choose the operating threshold by dollar cost, not F1

Date: 2026-07-21
Status: accepted

## Context

Every binary fraud classifier needs an operating threshold. The common
default is 0.5; the common "tuned" answer maximizes F1 on a validation
set. Both implicitly assume a false positive and a false negative cost
the same. In fraud operations they do not: a false positive costs a
fixed analyst review (75 dollars here, configurable), while a false
negative costs the transaction amount itself. Missing a 900 dollar
account takeover and missing a 4 dollar card test are not the same event.

## Decision

Select the threshold by minimizing measured dollars on the validation
window:

    cost(t) = review_cost * n_flagged(t) + sum(amount of missed fraud at t)

with the false negative term summed per transaction at its own amount.
Report the F1-optimal and default thresholds beside it, always in
dollars, and publish a review-cost sensitivity sweep.

## Consequences

- The operating point follows the economics. Measured on this dataset,
  the optimal threshold moves from 0.80 at a 25 dollar review cost to
  0.95 at 75 dollars to 0.975 at 150 dollars. F1 picks 0.955 in every
  case because it never sees a dollar.
- On the test window the cost-optimal threshold saves 9,871 dollars
  (30.5 percent) against the 0.5 default and 685 dollars against the
  F1-optimal point, while cutting false positives from 189 to 16.
- The tradeoff is explicit and business-legible: at 75 dollars per
  review the optimizer accepts missing 29 mostly small frauds (5,035
  dollars) to avoid paying 32,025 dollars in reviews.
- Limitation: a single global threshold. Cost asymmetry by amount
  suggests amount-conditional thresholds or expected-loss ranking as the
  next step; the analyst queue mart already ranks by score times amount.
