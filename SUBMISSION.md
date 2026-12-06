# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Naman Shukla
**Institution & Roll Identifier:** VIT-AP University — 23BCE8831
**GitHub Repository Link:** https://github.com/namanshukl4/valora-illiquid-asset-valuation
**Target Commit Hash:** Refer to the final `main` branch HEAD supplied with this submission.

## 1. Problem Definition

Illiquid fixed-income assets have sparse, stale and heterogeneous transaction evidence. Valuing them from a few unadjusted observations can produce misleading estimates and unjustified confidence.

VALORA estimates an indicative fair value for a fixed-rate bullet bond using comparable transactions. It quantifies resampling uncertainty, evaluates evidence quality and abstains when usable evidence is absent. The current scope is annual coupon payments and bullet repayment.

## 2. Solution Approach

The user supplies a target bond, benchmark yield and transaction observations.

1. Pydantic validates inputs and enforces unique transaction identifiers.
2. Stale observations are filtered.
3. Remaining observations are weighted by similarity, recency, quality and liquidity.
4. Normalized weights produce an estimated yield and benchmark-relative spread.
5. Seeded weighted bootstrap resampling estimates empirical yield dispersion; yield quantiles are translated into a price interval.
6. Diagnostics assess evidence count, effective sample size, concentration, freshness and potential outliers.
7. The engine returns a valuation, a low-evidence valuation, or explicit abstention.

The approach favors transparent calculations over an uncalibrated black-box model. Potential outliers are flagged, not silently removed.

## 3. User Interface Design

The deliverable provides a command-line interface, not a graphical interface or hosted API. Run `python -m valora.main` from the repository root to execute the synthetic demonstration and inspect the valuation, interval, spread, diagnostics and explanation.

## 4. System Architecture & Technical Approach

Separate modules handle domain validation, comparable weighting, pricing, uncertainty and reliability.

Raw evidence weight:

`w_i_raw = similarity_i × recency_i × quality_i × liquidity_i`

Weights are normalized to sum to one. Estimated yield is `sum(w_i × y_i)`; spread is estimated yield minus benchmark yield. Effective sample size uses the Kish expression `1 / sum(w_i²)`.

Annual coupon and principal cash flows are discounted at the estimated annual effective yield:

`P = sum(CF_t / (1 + y)^t)`

A seeded NumPy weighted bootstrap estimates the empirical yield interval. Its inverse price-yield relationship determines the price interval. Pydantic supplies immutable validated models; NumPy performs numerical calculations and sampling. No trained ML model is used because the available synthetic demonstration data cannot justify learned market calibration.

## 5. Invariants, Concurrency & Edge Conditions

The implementation validates finite, bounded inputs; rejects duplicate transaction IDs; normalizes weights; checks effective sample size and interval consistency; and rejects invalid discounting yields. Stale observations are excluded, outliers are flagged, and zero usable positive-weight evidence causes abstention without a fair value.

The interface is synchronous and processes one request per execution. Concurrent service capacity has not been implemented or benchmarked.

## 6. Empirical Benchmarks & Performance Metrics

Local benchmark environment: Python 3.11.9, NumPy 2.2.3, Windows 10 build 26300, five synthetic comparables, 2,000 bootstrap draws, 50 warm-ups and 500 measured valuations.

| Metric | Result |
|---|---:|
| Mean latency | 1.322 ms |
| Median latency | 1.190 ms |
| P95 latency | 2.124 ms |
| P99 latency | 2.858 ms |
| Throughput | 756.30 valuations/second |

These are single-process local microbenchmark results, excluding startup and imports. They do not establish production capacity, real-market accuracy or interval coverage. No real-market calibration or holdout accuracy is claimed.

## 7. Trade-Off Analysis & Scalability Limits

Transparent weighting is inspectable but its rules and thresholds need validation against real transactions. For N comparables and B bootstrap draws, bootstrap computation and sampled-array storage scale approximately as O(BN); cash-flow discounting scales with maturity. At ten times the observation count, batching bootstrap draws, profiling and memory-aware sampling may be needed. Persistent market-data ingestion and multi-user serving are outside scope.

## 8. AI Assistance Audit Log

AI assistance supported planning, code drafting, debugging and documentation. An initial design proposal represented abstention as an ordinary valuation result, even though that result required a fair value and interval. This conflated valuation with a decision not to value. The implementation instead uses a separate `ValuationOutcome`: abstained outcomes carry no valuation, while non-abstained outcomes must carry a matching valuation. A model validator enforces this invariant.
