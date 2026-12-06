# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate Name:** Naman Shukla
- **Institution & Roll Identifier:** VIT-AP University | 23BCE8831
- **GitHub Repository Link:** https://github.com/namanshukl4/valora-illiquid-asset-valuation
- **Target Commit Hash:** `[PENDING_FINAL_PUSH_SHA]` — *Finalization instruction: do not guess or embed a self-referential hash; after pushing the final commit to `main`, replace this placeholder with the exact 40-character pushed commit SHA (or supply it in the challenge portal).*

## 1. Problem Definition

Illiquid fixed-income assets trade infrequently across heterogeneous maturities, coupons, credit tiers, and liquidity regimes. Unweighted averaging or uncalibrated resampling obscures comparable mismatch and creates false precision. VALORA combines transparent comparable weighting, evidence diagnostics, explicit abstention, and empirical split conformal calibration for fixed-rate annual-coupon bullet bonds.

## 2. Solution Approach

VALORA separates two workflows:

1. **Core valuation and split conformal calibration engine:** Filters self-observations and stale records, computes Gaussian similarity, recency, quality, and liquidity weights, measures Kish effective sample size (`ESS`), flags concentration and MAD yield outliers, estimates weighted yield and empirical bootstrap dispersion, discounts annual cash flows, and evaluates split conformal intervals on pairwise-disjoint synthetic issuer/time partitions.
2. **NSE-backed comparable-yield report:** Parses a 106-row Indian corporate-bond snapshot (`2026-12-06`), enforces explicit ISIN-to-issuer JSON mappings, filters same-issuer securities by configurable maturity/coupon limits, and reports a similarity-weighted comparable YTM cross-check without manufacturing confidence intervals from aggregate rows.

Use case: For illiquid bond `INE556F08LA4`, VALORA surfaces `LOW_EVIDENCE` (2 comparables, `ESS=1.9984`, `-1.01 bps` vs observed `8.4100%`) or `ABSTAINED`/`NO_EVIDENCE` when usable evidence is absent.

## 3. User Interface Design

VALORA provides a synchronous CLI (`python -m valora.main` / `valora-demo`) with `--json` output and `--target-isin`, `--data`, `--issuer-map`, `--minimum-comparables`, `--max-maturity-gap-days`, `--max-coupon-gap-pct`, `--calibration`, and `--evaluate-all` flags. One command (`docker compose up --build --abort-on-container-exit`) builds and runs the full evaluation offline without credentials (`78.04 s` cold, `7.50 s` cached; exit code `0` on success, `2` on invalid input).

## 4. System Architecture & Technical Approach

Modular packages separate domain models (`core/`), ingestion and synthetic evaluation (`data/`), selection/weighting (`comparables/`), discounting (`pricing/`), bootstrap and conformal calibration (`inference/`), and diagnostics (`reliability/`).

Raw weights follow $w_i^{\text{raw}} = \text{sim}_i \cdot 2^{-\text{age}_i/h} \cdot \text{quality}_i \cdot \text{liquidity}_i$, normalized to sum to 1, with $\text{ESS} = 1 / \sum w_i^2$ and bullet bond price $\sum_{t=1}^T \text{CF}_t / (1+y)^t$. Split conformal calibration uses absolute yield residuals $s_i = |y_i - \hat{y}_i|$ and finite-sample rank $k = \lceil (n+1)(1-\alpha) \rceil$, refusing calibration when $k > n$ or sample size is below threshold. Because synthetic partitions share issuer profiles across multiple targets, observations exhibit within-issuer dependence rather than strict i.i.d. exchangeability; thus synthetic empirical coverage is an out-of-sample check, not a formal finite-sample guarantee or real-market coverage claim.

## 5. Invariants, Concurrency & Edge Conditions

Automated leakage guards verify pairwise issuer disjointness, strict partition valuation-window separation, observation-day length alignment, permitted comparable issuers, zero future observations, and zero target self-comparison. Twenty-two verified invariants enforce weight bounds/normalization, finite yield/discount domains, boolean rejection, deterministic sorting, abstention, MAD outlier flagging, malformed CSV/ISIN rejection, no ISIN-prefix inference, no fabricated CIs, and non-zero CLI error codes. Execution is synchronous single-process.

## 6. Empirical Benchmarks & Performance Metrics

**NSE Snapshot (`2026-12-06`, SHA-256 `9bc9a4659431cb6da8b5838e0e9285825627e8fe3a8743161c920def09e29e25`, 106 rows):** `INE556F08LA4` observed YTM `8.4100%`; 2 comparables yield `8.3999%` (`-1.01 bps`, `ESS=1.9984`, `LOW_EVIDENCE`, `interval=null`).

**Synthetic Split Conformal Evaluation (`seed=2026`, `90%` nominal, 80 calibration / 120 baseline / 60 regime-shift targets):** Calibration radius `53.82 bps` (`n=79` non-abstained, 1 abstained). Baseline held-out coverage: **non-abstained conformal `94.96%`** vs **abstention-inclusive overall `94.17%`** vs uncalibrated bootstrap `41.18%` (non-abstained); yield MAE `23.99 bps`, RMSE `29.95 bps`; conformal width `107.64 bps`. Multi-alpha non-abstained empirical coverage: `50%`->`52.10%`, `80%`->`82.35%`, `90%`->`94.96%`, `95%`->`96.64%`. Regime-shift coverage drops to `62.71%` (MAE `46.61 bps`). Synthetic metrics do not represent real-market accuracy.

**Microbenchmark (`Python 3.11.9`, `NumPy 2.2.3`, `Windows 10 build 26300`, warmed-up, imports excluded):** Core 5-comparable valuation (`B=2000`): mean `1.275 ms`, median `1.158 ms`, P95 `1.900 ms`, P99 `2.319 ms`, `784.20 ops/s`. At `N=1,000`: `149.136 ms` (`6.71 ops/s`). NSE report (`106` rows): `7.783 ms` (`128.48 ops/s`).

## 7. Trade-Off Analysis & Scalability Limits

Explicit issuer mapping prevents false cross-issuer pooling while limiting recall. NSE aggregates lack full cash-flow conventions. Bootstrap scales $O(BN)$; Vose alias sampling for $N \ge 32$ improved $N=1,000$ valuation `2.67x` (`398.1 ms` to `149.1 ms`), with `(B, N)` matrix allocation remaining the main bottleneck.

## 8. AI Assistance Audit Log

Google Antigravity (Gemini), VS Code, Python, pytest, and Docker supported engineering hardening, conformal calibration, leakage validation, testing, and documentation; earlier pre-commit-`7766fcd` LLM engine names are unrecorded in Git history and require candidate confirmation. Two real flaws were diagnosed and fixed: (1) packaging resolved `DEFAULT_DATA_PATH` via `parents[2]`, failing outside the repo root until bundled with `importlib.resources` fallback; (2) initial weighting lacked self-exclusion, tie-breakers, and out-of-sample calibration (`41.18%` bootstrap coverage), plus leakage checks omitted pairwise test/shift issuer checks and comparable-issuer checks. Tests, CLI, and Docker verified all fixes.
