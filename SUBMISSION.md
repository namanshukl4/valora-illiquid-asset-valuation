# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate:** Naman Shukla
- **Institution & Roll:** VIT-AP University | 23BCE8831
- **Repository:** https://github.com/namanshukl4/valora-illiquid-asset-valuation
- **Target Commit:** `7c20cfed2d4d657af5de511fa401b6cdd69e233c`

## 1. Problem Definition

Illiquid fixed-income assets trade infrequently across different maturities, coupons, credit tiers, and liquidity regimes. Unweighted averages and uncalibrated resampling can create misleading estimates and false precision. VALORA provides comparable-based valuation, evidence diagnostics, explicit abstention, and empirical uncertainty calibration for fixed-rate annual-coupon bullet bonds.

## 2. Solution Approach

VALORA implements two workflows:

1. **Core engine:** Filters stale records and target self-observations; weights comparables using similarity, recency, quality, and liquidity; measures effective sample size (ESS); detects concentrated weights and MAD outliers; estimates yield and bootstrap uncertainty; prices cash flows; and evaluates split conformal intervals.
2. **NSE report:** Processes a 106-row corporate-bond snapshot dated `2026-12-06`, uses explicit ISIN-to-issuer mappings, applies maturity/coupon filters, and reports weighted comparable YTM without inventing intervals from aggregate data.

**Use case:** For `INE556F08LA4`, the report identifies two comparables, weighted YTM `8.3999%` versus observed `8.4100%`, difference `-1.01 bps`, and `ESS=1.9984`, flagging `LOW_EVIDENCE`. Insufficient evidence triggers abstention.

## 3. User Interface Design

A synchronous CLI (`python -m valora.main` / `valora-demo`) supports JSON output and configurable target, data, issuer mapping, comparable thresholds, calibration, and full evaluation.

One-command Docker execution:

`docker compose up --build --abort-on-container-exit --exit-code-from valora`

Reported runtime: `78.04 s` cold, `7.50 s` cached. Exit codes: `0` success, `2` invalid input.

## 4. System Architecture & Technical Approach

Modular packages separate domain models (`core/`), ingestion (`data/`), comparable selection (`comparables/`), pricing (`pricing/`), inference (`inference/`), and diagnostics (`reliability/`).

For comparable `i`, raw weight combines similarity, exponential age decay, quality, and liquidity:

`raw(i) = similarity(i) × 2^(-age(i)/h) × quality(i) × liquidity(i)`

Normalized weights sum to one. Evidence concentration is measured by Kish ESS:

`ESS = 1 / sum(weight(i)^2)`

Low ESS indicates that few observations dominate the estimate. Weighted yield discounts annual coupon and principal cash flows:

`Price = sum(CF(t) / (1 + y)^t)`

For split conformal calibration, absolute yield residuals are sorted on a separate calibration set. The finite-sample rank is `k = ceil((n + 1) × (1 - alpha))`. Calibration is refused if `k > n` or the sample is below the configured minimum. Synthetic targets share issuer profiles, so within-issuer dependence prevents claiming formal finite-sample coverage guarantees.

## 5. Invariants, Concurrency & Edge Conditions

Leakage checks enforce issuer disjointness, valuation-window separation, observation-day alignment, permitted comparable issuers, no future observations, and no target self-comparison. Twenty-two verified invariants cover weight normalization, valid pricing domains, deterministic ordering, abstention, outlier detection, malformed inputs, explicit ISIN mapping, no fabricated intervals, and CLI error handling. Execution is synchronous and single-process.

## 6. Empirical Benchmarks & Performance Metrics

**NSE snapshot:** 106 rows; SHA-256 `9bc9a4659431cb6da8b5838e0e9285825627e8fe3a8743161c920def09e29e25`. Target `INE556F08LA4`: observed YTM `8.4100%`; weighted comparable YTM `8.3999%`; `ESS=1.9984`; `LOW_EVIDENCE`; no interval.

**Synthetic evaluation:** Seed `2026`; 90% nominal level; 80 calibration, 120 baseline, and 60 regime-shift targets. Calibration radius: `53.82 bps` (79 non-abstained). Baseline coverage: `94.96%` non-abstained conformal, `94.17%` including abstentions, versus `41.18%` uncalibrated bootstrap. Yield MAE/RMSE: `23.99/29.95 bps`. Under regime shift, coverage fell to `62.71%` and MAE rose to `46.61 bps`. Results are synthetic, not real-market guarantees.

**Performance:** Python 3.11.9, NumPy 2.2.3, Windows 10. Five-comparable valuation (`B=2000`): mean `1.275 ms`, P95 `1.900 ms`, P99 `2.319 ms`, `784.20 ops/s`. At 1,000 comparables: `149.136 ms`. NSE report: `7.783 ms`.

## 7. Trade-Off Analysis & Scalability Limits

Explicit issuer mapping prevents false cross-issuer pooling but reduces recall. NSE aggregates lack complete cash-flow conventions. Bootstrap costs `O(BN)`. Vose alias sampling for `N ≥ 32` improved 1,000-comparable valuation by `2.67×` (`398.1` to `149.1 ms`); matrix allocation remains a bottleneck.

## 8. AI Assistance Audit Log

**AI tools:** OpenAI ChatGPT (GPT-6) supported architecture, review, debugging, statistical methodology, testing, and documentation. Google Antigravity (Gemini; exact version not retained) supported implementation, calibration, leakage validation, and tests. **Engineering tools:** VS Code, Python 3.11, pytest, Docker.

**Flaws identified and corrected:** An initial `Path.parents[2]` data-path assumption failed outside the repository root; it was replaced with an `importlib.resources` fallback. Initial weighting/calibration logic also lacked sufficient self-exclusion, deterministic tie-breaking, and leakage checks. Bootstrap coverage was `41.18%` against a 90% nominal target. Corrections included self-exclusion, deterministic ordering, issuer-disjointness and permitted-comparable checks, and finite-sample split conformal rank handling.

All reported metrics are empirical results from the documented snapshot or synthetic datasets.
