# Problem 2 - Illiquid Asset Valuation and Uncertainty Calibration

- **Candidate Name:** Naman Shukla
- **Institution & Roll Identifier:** VIT-AP University - 23BCE8831
- **GitHub Repository Link:** https://github.com/namanshukl4/valora-illiquid-asset-valuation
**Target Commit Hash:** Final pushed `main` branch HEAD; the exact SHA is supplied separately in the challenge submission.

## 1. Problem Definition

Illiquid fixed-income assets have sparse and heterogeneous market evidence. A small number of unadjusted observations can produce misleading estimates and unjustified confidence. VALORA addresses this through explicit comparable selection, similarity weighting, evidence diagnostics, uncertainty analysis, and abstention. The core pricing engine supports fixed-rate bullet bonds with annual coupon cash flows.

## 2. Solution Approach

VALORA provides two distinct workflows:

1. A modular valuation engine that validates bond and observation inputs, filters stale evidence, weights comparables by similarity, recency, quality, and liquidity, estimates weighted yield, and uses seeded weighted bootstrap resampling to measure empirical dispersion before cash-flow discounting.
2. An NSE-backed evidence report that parses an actual corporate-bond market snapshot, selects eligible same-issuer securities using an explicit issuer mapping and maturity/coupon limits, and calculates a similarity-weighted comparable yield.

The NSE workflow deliberately does not infer fair value or a confidence interval from aggregate security-level rows. It reports evidence strength and returns `NO_EVIDENCE` when no eligible comparables exist.

## 3. User Interface Design

The deliverable provides a parameterized command-line interface and structured JSON report, not a graphical interface or hosted API. Evaluators can run `python -m valora.main` from the repository root or use the installed `valora-demo` command. Options include target ISIN, input CSV, issuer mapping, minimum comparable count, and JSON output. A Dockerfile supports container execution.

## 4. System Architecture & Technical Approach

Separate modules handle CSV ingestion, domain validation, comparable selection and weighting, cash-flow pricing, uncertainty estimation, and reliability diagnostics.

For the core engine, raw comparable weight is:

`w_i_raw = similarity_i * recency_i * quality_i * liquidity_i`

Weights are normalized to sum to one. Estimated yield is `sum(w_i * y_i)`. Effective sample size uses the Kish expression `1 / sum(w_i^2)`. Annual coupon and principal cash flows are discounted at the annual effective yield:

`P = sum(CF_t / (1 + y)^t)`

The core engine uses NumPy weighted bootstrap resampling. The NSE workflow uses explicit same-issuer eligibility, Gaussian maturity/coupon similarity, and normalized similarity weights. Trade counts remain metadata, not independent samples. Pydantic validates domain models and configuration. No trained ML model is used.

## 5. Invariants, Concurrency & Edge Conditions

The implementation validates finite inputs, identifiers, duplicate observations, dates, yields, and weights. It checks effective sample size, concentration, freshness, and potential outliers. Invalid discounting yields are rejected. The core engine explicitly represents abstention without a valuation. The NSE workflow reports `LOW_EVIDENCE` when fewer than the configured minimum of three eligible comparables are available and does not manufacture an interval. With no eligible comparables, it returns `NO_EVIDENCE` and null estimate fields. The CLI is synchronous; concurrent serving has not been implemented or benchmarked.

## 6. Empirical Benchmarks & Performance Metrics

The included NSE snapshot was retrieved on 2026-12-06 and contains 106 ISIN-level aggregate security observations. Its SHA-256 is `9bc9a4659431cb6da8b5838e0e9285825627e8fe3a8743161c920def09e29e25`.

For target ISIN `INE556F08LA4`, observed YTM is 8.4100%. Two eligible same-issuer comparables produce a similarity-weighted YTM of 8.3999%, a difference of -1.01 basis points. Effective sample size is 1.9984 and status is `LOW_EVIDENCE`. No confidence interval is reported because the source rows are aggregate security-level observations, not independent transaction-level records.

Separate core-engine microbenchmark: Python 3.11.9, NumPy 2.2.3, Windows 10 build 26300, five synthetic comparables, 2,000 bootstrap draws, 50 warm-ups, and 500 measured valuations. Mean latency is 1.322 ms, median 1.190 ms, P95 2.124 ms, P99 2.858 ms, and throughput 756.30 valuations/second. This is a local single-process synthetic benchmark, not evidence of real-market accuracy, coverage, or production capacity.

## 7. Trade-Off Analysis & Scalability Limits

Explicit issuer mapping prioritizes defensible comparables over broad but potentially incorrect matches. The current NSE snapshot lacks fields required for complete bond cash-flow reconstruction and separate credit/liquidity adjustments. Similarity thresholds require validation on richer historical data. For N comparables and B bootstrap draws, bootstrap computation scales approximately as O(BN). At ten times the observation count, batching draws, profiling, and memory-aware sampling may be needed. Persistent ingestion and multi-user serving are outside scope.

## 8. AI Assistance Audit Log

AI assistance supported planning, code drafting, debugging, test development, and documentation. One packaging flaw occurred when the installed package location caused the CLI to resolve the data path outside the Docker application directory. The issue was diagnosed by comparing container output with the filesystem layout. The Dockerfile was corrected to set the project source path explicitly. The rebuilt container then executed the NSE-backed report successfully, and the test suite and CLI output were used to verify the correction.
