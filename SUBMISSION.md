# Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Naman Shukla
**Institution & Roll Identifier:** VIT-AP University - 23BCE8831
**GitHub Repository Link:** https://github.com/namanshukl4/valora-illiquid-asset-valuation
**Target Commit Hash:** Refer to the final main branch HEAD supplied with this submission.

## 1. Problem Definition

Illiquid fixed-income assets have sparse, heterogeneous market evidence. Using a small number of unadjusted observations can produce misleading estimates and unjustified confidence. VALORA addresses this through explicit comparable selection, similarity weighting, evidence diagnostics and uncertainty-aware valuation methods. Its core pricing engine supports fixed-rate bullet bonds with annual coupon cash flows.

## 2. Solution Approach

VALORA contains two connected workflows:

1. A modular valuation engine that validates bond and transaction inputs, filters stale observations, weights comparables by similarity, recency, quality and liquidity, and estimates yield and price uncertainty using seeded weighted bootstrap resampling.
2. An NSE-backed evidence report that parses an actual corporate-bond market snapshot, selects eligible same-issuer securities using an explicit issuer mapping and maturity/coupon limits, and calculates a similarity-weighted comparable yield.

The NSE workflow deliberately does not infer a fair value or confidence interval from aggregate security-level rows. It reports evidence strength and abstains from unsupported conclusions.

## 3. User Interface Design

The deliverable provides a command-line interface and structured JSON evidence report, not a graphical interface or hosted API. Run `valora-demo` or `python -m valora.main` from the repository root. The default command loads the included NSE CSV snapshot and prints the comparable evidence report.

## 4. System Architecture & Technical Approach

Separate modules handle data ingestion, domain validation, comparable selection and weighting, cash-flow pricing, uncertainty and reliability diagnostics.

For the core engine, raw comparable weight is:

`w_i_raw = similarity_i * recency_i * quality_i * liquidity_i`

Weights are normalized to sum to one. Estimated yield is `sum(w_i * y_i)`. Effective sample size uses the Kish expression `1 / sum(w_i^2)`. Annual coupon and principal cash flows are discounted at the annual effective yield:

`P = sum(CF_t / (1 + y)^t)`

The core engine uses NumPy weighted bootstrap resampling. The NSE workflow uses explicit same-issuer eligibility, Gaussian maturity/coupon similarity and normalized similarity weights. Reported trade counts remain metadata, not independent samples. Pydantic validates domain models and configuration. No trained ML model is used.

## 5. Invariants, Concurrency & Edge Conditions

The implementation validates finite inputs, identifiers, duplicate observations, dates, yields and weights. It checks effective sample size, concentration, freshness and outliers. Invalid discounting yields are rejected. The core engine explicitly represents abstention without a valuation. The NSE workflow reports LOW_EVIDENCE when fewer than three eligible comparables are available and does not manufacture an interval. The CLI is synchronous; concurrent serving has not been implemented or benchmarked.

## 6. Empirical Benchmarks & Performance Metrics

The included NSE snapshot was retrieved on 2026-12-06 and contains 106 ISIN-level aggregate security observations. Its SHA-256 is `9bc9a4659431cb6da8b5838e0e9285825627e8fe3a8743161c920def09e29e25`.

For target ISIN `INE556F08LA4`, observed YTM is 8.4100%. Two eligible same-issuer comparables produce a similarity-weighted YTM of 8.3999%, a difference of -1.01 basis points. Effective sample size is 1.9984 and status is LOW_EVIDENCE. No confidence interval is reported: the source rows are aggregate security-level observations, not independent transaction-level records.

Separate core-engine microbenchmark: Python 3.11.9, NumPy 2.2.3, Windows 10 build 26300, five synthetic comparables, 2,000 bootstrap draws, 50 warm-ups and 500 measured valuations. Mean latency 1.322 ms, median 1.190 ms, P95 2.124 ms, P99 2.858 ms and throughput 756.30 valuations/second. This is a local single-process synthetic benchmark, not real-market accuracy, coverage or production capacity.

## 7. Trade-Off Analysis & Scalability Limits

Explicit issuer mapping prioritizes defensible comparables over broad but potentially incorrect matches. The current NSE snapshot lacks several fields required for complete bond cash-flow and credit adjustments. Similarity thresholds require validation on richer historical data. For N comparables and B bootstrap draws, bootstrap computation scales approximately as O(BN). At ten times the observation count, batching draws, profiling and memory-aware sampling may be needed. Persistent ingestion and multi-user serving are outside scope.

## 8. AI Assistance Audit Log

AI assistance supported planning, code drafting, debugging and documentation. One packaging flaw occurred when the installed package location caused the CLI to resolve the data path outside the Docker application directory. The issue was diagnosed by comparing the container output and filesystem layout. The Dockerfile was corrected to set the project source path explicitly, and the rebuilt container successfully executed the NSE-backed report. The implementation and tests were then used to verify the correction.
