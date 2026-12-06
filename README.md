# VALORA — Probabilistic Valuation & Uncertainty Intelligence Engine

**Yubi Engineering Campus Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

VALORA is a deterministic, auditable fixed-income valuation and uncertainty-calibration prototype. It estimates yields and fair values for illiquid fixed-rate bullet bonds from comparable market observations, quantifies uncertainty explicitly, calibrates out-of-sample prediction intervals using distribution-free split conformal prediction, and abstains rather than fabricating precision when usable evidence is absent.

The repository separates two complementary workflows:

1. **Core valuation and conformal calibration engine:** values fixed-rate annual-coupon bullet bonds using similarity-, recency-, quality-, and liquidity-weighted comparable trades, weighted bootstrap resampling dispersion, reliability diagnostics, and leak-free split conformal prediction intervals evaluated on synthetic multi-issuer, multi-regime bond datasets.
2. **NSE-backed comparable-yield report:** ingests a dated snapshot of Indian corporate-bond aggregate market data (`data/raw/nse_corporate_bond_trades.csv`), enforces explicit ISIN-to-issuer mappings, filters eligible same-issuer comparables, computes a similarity-weighted comparable YTM, and abstains (`NO_EVIDENCE`) or warns (`LOW_EVIDENCE`) when evidence is insufficient.

VALORA is an engineering and quantitative research prototype, not a production pricing service or investment advice system.

---

## 1. Problem Context

Illiquid corporate bonds trade infrequently and unevenly across maturities, coupons, credit tiers, and liquidity regimes. Naive averaging across heterogeneous observations obscures model mismatch and produces overconfident estimates. VALORA addresses this by:

- Excluding target self-comparisons, future observations, and stale evidence before inference.
- Scoring comparable similarity smoothly using Gaussian kernels and exponential recency decay.
- Computing Kish effective sample size (`ESS`) and concentration/MAD-outlier diagnostics.
- Separating indicative point estimates, empirical bootstrap resampling dispersion, calibrated split-conformal prediction intervals, observed ranges, and non-probabilistic reliability heuristics.
- Refusing to invent confidence intervals from aggregate security-level NSE rows.

---

## 2. System Architecture

```mermaid
flowchart TD
    A[Valuation Request or NSE Snapshot] --> B[Pydantic and CSV Validation]
    B --> C[Self-Comparison and Freshness Guards]
    C --> D[Comparable Selection and Weighting]
    D --> E[Normalized Weights and Kish ESS]
    E --> F[Reliability Diagnostics and MAD Outliers]
    F --> G{Usable Evidence?}
    G -->|No| H[Abstain: ABSTAINED or NO_EVIDENCE]
    G -->|Yes| I[Weighted Yield Estimate]
    I --> J[Weighted Bootstrap Dispersion]
    I --> K[Split Conformal Calibration Interval]
    J --> L[Annual Cash-Flow Discounting]
    K --> L
    L --> M[Text or JSON Audit Report]
```

### Module-by-Module Organization

| Path | Responsibility |
|---|---|
| `src/valora/core/models.py` | Frozen Pydantic domain models (`Bond`, `TradeObservation`, `ValuationRequest`, `ValuationResult`) with finite-domain and bool-rejection guards |
| `src/valora/core/outcomes.py` | `ValuationOutcome` contract enforcing strict consistency for `VALUED`, `LOW_EVIDENCE`, and `ABSTAINED` |
| `src/valora/data/nse_csv.py` | NSE CSV parser, ISIN/numeric/malformed-row validation, descriptor coupon/maturity extraction, SHA-256 provenance |
| `src/valora/data/synthetic.py` | Deterministic five-comparable synthetic request for microbenchmarks and unit smoke tests |
| `src/valora/data/evaluation.py` | Deterministic synthetic multi-issuer, multi-period, multi-regime evaluation dataset with strict leakage prevention |
| `src/valora/comparables/weighting.py` | Core Gaussian similarity, recency decay, quality/liquidity weighting, self-exclusion, deterministic tie-breaking, Kish `ESS` |
| `src/valora/comparables/nse_selection.py` | Explicit same-issuer NSE selection with configurable maturity/coupon limits and rejection auditing |
| `src/valora/pricing/cashflows.py` | Annual coupon and principal cash-flow schedule generation |
| `src/valora/pricing/discounting.py` | Annual effective yield discounting with strict domain validation |
| `src/valora/pricing/engine.py` | End-to-end `value_bond` orchestration combining filtering, weighting, diagnostics, bootstrap, and pricing |
| `src/valora/inference/uncertainty.py` | Seeded weighted bootstrap resampling (`np.random.choice` for `N < 32`, Vose alias sampling for `N >= 32`) |
| `src/valora/inference/calibration.py` | Split conformal calibration, finite-sample quantile checking, bucketed coverage evaluation, and regime-shift analysis |
| `src/valora/inference/nse_yield.py` | NSE similarity-weighted yield cross-check and `NO_EVIDENCE`/`LOW_EVIDENCE`/`SUFFICIENT_COMPARABLES` statusing |
| `src/valora/reliability/diagnostics.py` | Freshness, minimum comparable, `ESS`, weight-concentration, and MAD outlier diagnostics |
| `src/valora/main.py` | Parameterized CLI (`valora-demo`) supporting NSE reporting, calibration evaluation, `--evaluate-all`, and `--json` |

---

## 3. Data Ingestion & Comparable Selection

### NSE CSV Ingestion (`src/valora/data/nse_csv.py`)

1. Validates CSV headers, rejects malformed rows with extra or missing columns, rejects invalid or duplicate ISINs (`^[A-Z]{2}[A-Z0-9]{10}$`), rejects non-finite (`NaN`/`Inf`) or negative/zero prices, and validates non-negative integer trade counts.
2. Parses coupon rates preceding known instrument tokens (`NCD`, `BD`, `BOND`, `LOA`) and maturity dates prior to `FV` tokens, leaving ambiguous fields `None` instead of guessing.
3. Records SHA-256 digest and retrieval metadata (`2026-12-06`, 106 ISIN-level rows).

### Comparable Selection (`src/valora/comparables/`)

- **NSE workflow (`nse_selection.py`):** Requires an explicit ISIN-to-issuer JSON mapping (never infers issuer identity from ISIN prefixes). Excludes the target ISIN, validates mapping keys, filters by `max_maturity_gap_days` (default `730`) and `max_coupon_gap_pct` (default `2.0`), scores Gaussian similarity, and sorts deterministically by `(-similarity_score, isin)`.
- **Core engine (`weighting.py`):** Excludes observations matching the target `security_id` (case-insensitive) and observations older than `max_observation_age_days` (default `365`). Weights comparables by `similarity * recency * quality * liquidity`, normalizes to sum to `1.0`, and sorts deterministically by `(-normalized_weight, transaction_id, security_id)`.

---

## 4. Mathematical Formulation

1. **Gaussian Feature Similarity:**
   $$\text{sim}(d, s) = \exp\!\left(-\frac{1}{2}\left(\frac{d}{s}\right)^2\right)$$
2. **Core Comparable Raw Weight:**
   $$w_i^{\text{raw}} = \text{similarity}_i \times 2^{-\text{age}_i / h} \times \text{quality}_i \times \text{liquidity}_i, \qquad w_i = \frac{w_i^{\text{raw}}}{\sum_j w_j^{\text{raw}}}$$
3. **Kish Effective Sample Size:**
   $$\text{ESS} = \frac{1}{\sum_i w_i^2}$$
4. **Weighted Yield & Annual Bullet Bond Price:**
   $$\hat{y} = \sum_i w_i y_i, \qquad P(y) = \sum_{t=1}^{T} \frac{\text{CF}_t}{(1 + y)^t}$$
5. **Split Conformal Prediction (Gap C):**
   On a disjoint non-abstained calibration set of size $n$ with absolute yield residuals $s_i = |y_i - \hat{y}_i|$, the finite-sample conformal rank at nominal coverage $1 - \alpha$ is:
   $$k = \lceil (n + 1)(1 - \alpha) \rceil$$
   When $n \ge \text{min\_calibration\_samples}$ and $k \le n$, the calibrated radius is $\hat{q} = s_{(k)}$ and the yield prediction interval is $[\max(y_{\min}, \hat{y} - \hat{q}), \hat{y} + \hat{q}]$, mapped monotonically to price bounds $[P(\hat{y} + \hat{q}), P(\hat{y} - \hat{q})]$. If $k > n$ or $n$ is below threshold, VALORA refuses to emit a calibrated interval (`is_calibrated=False`).

---

## 5. Uncertainty Semantics, Calibration & Abstention

VALORA maintains strict semantic separation across all outputs:

| Quantity | Meaning | Statistical Guarantee |
|---|---|---|
| Indicative point estimate | Weighted comparable yield / discounted price | None (point estimate only) |
| Bootstrap uncertainty interval | Seeded weighted empirical resampling dispersion (`alpha=0.10`, `2000` draws) | None; under-covers out-of-sample when comparable dispersion differs from target residual |
| Calibrated prediction interval | Split conformal interval from disjoint calibration residuals | Formal marginal coverage $\ge 1 - \alpha$ holds only under strict exchangeability; NOT conditional coverage across subgroups and NOT guaranteed when issuer profiles are shared |
| Empirical observed range | Min/max yield of selected NSE comparables | Descriptive range only; NOT a confidence interval |
| Reliability heuristic | Weighted diagnostic score in `[0, 1]` | Heuristic index; NOT a probability of correctness |

### Abstention and Evidence Outcomes

- **`VALUED`:** Usable comparables $\ge 3$, `ESS >= 2.0`, and `max_weight_share <= 0.75`.
- **`LOW_EVIDENCE`:** Positive-weight evidence exists, but count, `ESS`, or concentration thresholds fail. Returns indicative estimate with explicit warnings.
- **`ABSTAINED` / `NO_EVIDENCE`:** Zero positive-weight comparables (all stale, self-observations only, zero quality/liquidity, or zero eligible NSE comparables). Returns `valuation=None` / `comparable_yield_pct=None`.

### Synthetic Calibration Results (`seed=2026`, nominal `90.0%`)

Evaluated across pairwise-disjoint issuer groups and strictly separated valuation time windows (80 calibration targets: 79 non-abstained, 1 abstained; 120 baseline held-out targets: 119 non-abstained, 1 abstained; 60 stressed regime-shift targets: 59 non-abstained, 1 abstained), enforcing 6 automated leakage guards (`verify_dataset_leakage_guards`: pairwise disjoint issuer groups, partition time-window separation, observation-day length alignment, permitted partition comparable issuers, no future observations, and no target self-comparison):

- **Statistical caveat:** Because targets within each synthetic partition share a finite pool of synthetic issuer profiles (`10` calibration, `12` test, `8` shifted), observations are clustered by issuer rather than strictly i.i.d. exchangeable. Therefore, these results serve as an empirical out-of-sample residual-quantile check — **not** a formal finite-sample guarantee and **not** evidence of real-market coverage.
- **Conformal half-width radius (`90%`):** `53.82 bps` (`mean=107.64 bps`, `median=107.64 bps`; price width `mean=45.2901`, `median=43.1229`).
- **Held-out baseline conformal coverage:** `94.96%` non-abstained vs. `94.17%` abstention-inclusive overall (treating abstentions as uncovered), compared with **uncalibrated bootstrap coverage of `41.18%`** (non-abstained).
- **Point-estimate error (baseline):** Yield MAE `23.99 bps`, RMSE `29.95 bps`; Price MAE `10.4381`, RMSE `15.0324`.
- **Coverage by maturity bucket (non-abstained):** `short_1_3y` `95.00%` (`n=40`), `medium_4_7y` `100.00%` (`n=40`), `long_8_15y` `89.74%` (`n=39`, `1` abstained).
- **Coverage by liquidity bucket (non-abstained):** `high` `95.00%` (`n=40`), `medium` `100.00%` (`n=39`, `1` abstained), `low` `90.00%` (`n=40`).
- **Coverage by evidence status:** `VALUED` `95.28%` (`n=106`), `LOW_EVIDENCE` `92.31%` (`n=13`), `ABSTAINED` `N/A` (`1` abstained).
- **Multi-alpha calibration table (non-abstained):** `50%` -> `52.10%` (`20.79 bps`), `80%` -> `82.35%` (`40.88 bps`), `90%` -> `94.96%` (`53.82 bps`), `95%` -> `96.64%` (`64.01 bps`).
- **Stressed regime-shift slice (exchangeability violated):** Coverage drops to `62.71%` (yield MAE `46.61 bps`), demonstrating honestly that distribution shifts degrade marginal conformal guarantees.

---

## 6. NSE Dataset Provenance & Synthetic Distinction

- **Included snapshot:** `data/raw/nse_corporate_bond_trades.csv` (and packaged fallback inside `valora.data`).
- **Source:** NSE Corporate Bonds Traded on Exchange (`2026-12-06`), `106` ISIN-level aggregate rows, SHA-256 `9bc9a4659431cb6da8b5838e0e9285825627e8fe3a8743161c920def09e29e25`.
- **Target `INE556F08LA4` (SIDBI 6.74% 10-Jun-2029):** Observed WAP `96.8688`, observed YTM `8.4100%`, `2` eligible comparables (`INE556F08LG1`, `INE556F08KR0`), weighted comparable YTM `8.3999%` (`-1.01 bps`), `ESS=1.9984`, status `LOW_EVIDENCE`, `interval=None`.
- **Synthetic vs. real data:** NSE rows are security-level aggregates, not independent trade tickets, so VALORA does not infer fair value or confidence intervals from them. All calibration, regime-shift, and scaling benchmarks use synthetic data and must not be interpreted as real-market accuracy.

---

## 7. Quickstart, One-Command Execution & Reproducibility

### Prerequisites

- Docker Desktop (with Docker Compose v2+), **or** Python 3.11 (`>=3.11,<3.12`) with `pip`.
- No database, API keys, external credentials, or live network feeds are needed at runtime.

### One-Command End-to-End Execution (Docker Compose)

```powershell
docker compose up --build --abort-on-container-exit
```

- Builds the image using the pinned base digest and `constraints.txt`, runs both the NSE comparable-yield report and the synthetic split-conformal calibration evaluation (`--evaluate-all`), prints the full audit report, and exits cleanly with container exit code `0` (or non-zero on failure).
- Verified elapsed time: `78.04 s` on cold build+run (`< 180 s` limit), `7.50 s` on cached rebuild+run.

### Standalone Docker Commands

```powershell
docker build -t valora .
docker run --rm valora
docker run --rm valora --json
docker run --rm valora --calibration
```

### Local Python Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --no-cache-dir -c constraints.txt -e ".[dev]"
```

### CLI Usage Examples

```powershell
python -m valora.main
python -m valora.main --target-isin INE556F08LA4 --minimum-comparables 2
python -m valora.main --issuer-map .\issuer_map.json --max-maturity-gap-days 900 --max-coupon-gap-pct 2.5
python -m valora.main --calibration
python -m valora.main --evaluate-all
python -m valora.main --json
```

### Sample JSON Output (`python -m valora.main --json`, truncated lists)

```json
{
  "data_source": {
    "name": "NSE Corporate Bonds Traded on Exchange",
    "retrieved_on": "2026-12-06",
    "record_count": 106,
    "sha256": "9bc9a4659431cb6da8b5838e0e9285825627e8fe3a8743161c920def09e29e25"
  },
  "comparable_estimate": {
    "target_observed_yield_pct": 8.41,
    "similarity_weighted_comparable_yield_pct": 8.399918,
    "difference_from_target_bps": -1.0082,
    "comparable_security_count": 2,
    "effective_sample_size": 1.9984,
    "status": "LOW_EVIDENCE",
    "interval": null
  }
}
```

### Reproducibility Guarantees

- **Immutable Docker Base Image:** `Dockerfile` pins `python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34` (`3.11.18-slim-trixie`, verified via `docker buildx imagetools inspect python:3.11-slim`). Container executes as non-root user `valora` (`UID 10001`).
- **Pinned Dependencies:** `pyproject.toml` pins all direct build (`setuptools==75.8.0`, `wheel==0.45.1`), runtime (`numpy==2.2.3`, `pydantic==2.10.6`), and dev (`pytest==8.3.4`) packages; `constraints.txt` pins transitive dependencies (`annotated-types==0.8.0`, `pydantic_core==2.27.2`, `typing_extensions==4.16.0`, etc.).
- **Deterministic Execution:** Fixed random seeds (`seed=42` bootstrap, `seed=2026` calibration) and deterministic tie-broken sorting ensure reproducible outputs across runs and input permutations.

---

## 8. Tests, Invariant Traceability & Benchmarks

### Run Tests & Benchmarks

```powershell
pytest -v
python tests/benchmarks/benchmark_engine.py
```

Verified suite: **151 passing tests** (`24.71 s`).

### Engineering Traceability & Invariant Matrix

| ID / Requirement | Source Module | Test File & Case | Verified Outcome |
|---|---|---|---|
| Inv 1: No target self-comparison | `comparables/weighting.py`, `pricing/engine.py` | `test_invariants.py::test_inv_01_no_target_self_comparison` | Self-observations excluded; all-self abstains |
| Inv 2–4: Non-negative, finite, normalized weights | `comparables/weighting.py` | `test_invariants.py::test_inv_02..04` | Weights `>=0`, finite, sum to `1.0` |
| Inv 5: Deterministic & permutation-invariant | `comparables/weighting.py`, `inference/uncertainty.py` | `test_invariants.py::test_inv_05_deterministic_output_across_runs_and_permutations` | Identical outputs across reversed inputs |
| Inv 6–8: Yield, discount, cashflow domain validation | `core/models.py`, `pricing/discounting.py` | `test_invariants.py::test_inv_06..08` | Invalid yields, periods, and bools rejected |
| Inv 9–11: Stale filtering, abstention, low evidence | `pricing/engine.py`, `reliability/diagnostics.py` | `test_invariants.py::test_inv_09..11` | Stale dropped; `ABSTAINED`/`LOW_EVIDENCE` enforced |
| Inv 12–14: Kish `ESS`, concentration, MAD outliers | `reliability/diagnostics.py` | `test_invariants.py::test_inv_12..14` | `ESS <= N_pos`, flags concentration and outliers |
| Inv 15–16: Duplicate rejection, no fake CIs | `core/models.py`, `inference/calibration.py` | `test_invariants.py::test_inv_15..16` | Rejects duplicates; `interval=None` on NSE/sparse cal |
| Inv 17–18: No leakage, no ISIN-prefix inference | `inference/calibration.py`, `comparables/nse_selection.py` | `test_invariants.py::test_inv_17..18`, `test_calibration.py` | Pairwise disjoint issuers, time-window & comparable-issuer guards; unmapped ISINs rejected |
| Inv 19–22: Config validation, CLI exit codes, JSON, zero-cred | `main.py`, config dataclasses | `test_invariants.py::test_inv_19..22` | Exit code `2` on invalid CLI; parseable JSON offline |
| Gap C: Split conformal calibration & regime shift | `inference/calibration.py`, `data/evaluation.py` | `test_calibration.py` (8 tests) | Finite-sample rank, sparse refusal, stratified metrics |
| Gap D: Adversarial CSV, custom maps, 100x1000 & 10000 stress | `data/nse_csv.py`, `main.py`, `weighting.py` | `test_adversarial_and_scaling.py` (5 tests) | Malformed CSV/maps rejected; stress workloads pass |

### Measured Benchmark Results

Environment: Python `3.11.9`, NumPy `2.2.3`, `Windows-10-10.0.26300-SP0`, single-process warmed-up runs excluding startup and imports:

| Benchmark | Obs (`N`) | Draws (`B`) | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Throughput (ops/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Core valuation (`value_bond`) | 5 | 2,000 | 1.275 | 1.158 | 1.900 | 2.319 | 784.20 |
| Core valuation (`value_bond`) | 100 | 2,000 | 10.761 | 10.450 | 13.178 | 14.696 | 92.93 |
| Core valuation (`value_bond`) | 1,000 | 2,000 | 149.136 | 146.122 | 187.557 | 198.072 | 6.71 |
| Comparable weighting | 5 | 0 | 0.051 | 0.049 | 0.059 | 0.081 | 19,589.33 |
| Comparable weighting | 1,000 | 0 | 9.338 | 8.900 | 12.693 | 15.764 | 107.09 |
| Comparable weighting | 10,000 | 0 | 109.248 | 103.614 | 137.573 | 149.837 | 9.15 |
| Bootstrap inference (alias `N>=32`) | 1,000 | 2,000 | 119.249 | 116.615 | 133.101 | 142.328 | 8.39 |
| NSE selection (106 / 1,060 rows) | 106 / 1,060 | 0 | 0.170 / 1.659 | 0.138 / 1.447 | 0.287 / 2.505 | 0.523 / 3.683 | 5,866.53 / 602.66 |
| Full NSE report (CSV + select + est) | 106 | 0 | 7.783 | 6.973 | 10.710 | 14.051 | 128.48 |

**10x Scaling Bottlenecks:** (1) Bootstrap resampling allocates an `(B, N)` index matrix (~16 MB at `N=1,000, B=2,000`); replacing `np.random.choice` with Vose alias sampling for `N >= 32` reduced `N=1,000` valuation latency from `398.1 ms` to `149.1 ms` (`2.67x`), with remaining cost dominated by `(B, N)` matrix allocation and array gather. (2) Comparable weighting materializes `N` Python dataclasses and sorts `O(N log N)`. (3) NSE reporting re-reads and SHA-256 hashes the CSV on each call.

---

## 9. Configuration Options & Limitations

CLI flags: `--target-isin`, `--data`, `--issuer-map`, `--minimum-comparables`, `--max-maturity-gap-days` (730), `--max-coupon-gap-pct` (2.0), `--maturity-scale-days` (365.0), `--coupon-scale-pct` (1.0), `--calibration`, `--evaluate-all`, `--json`.

**Limitations:** Fixed-rate annual-pay bullet bonds only (no accrued interest, embedded options, or default recovery); NSE snapshot lacks full cash-flow conventions and represents security-level aggregates; explicit issuer mapping required; split conformal coverage is marginal under exchangeability and degrades under regime shifts; synchronous CLI with no concurrent serving layer.

---

## 10. Directory Structure

```text
valora-illiquid-asset-valuation/
├── Dockerfile
├── compose.yaml
├── constraints.txt
├── pyproject.toml
├── README.md
├── SUBMISSION.md
├── data/raw/nse_corporate_bond_trades.csv
├── src/valora/
│   ├── main.py
│   ├── core/{models.py,outcomes.py}
│   ├── data/{nse_csv.py,synthetic.py,evaluation.py,nse_corporate_bond_trades.csv}
│   ├── comparables/{weighting.py,nse_selection.py}
│   ├── pricing/{cashflows.py,discounting.py,engine.py}
│   ├── inference/{uncertainty.py,calibration.py,nse_yield.py}
│   └── reliability/diagnostics.py
└── tests/
    ├── benchmarks/benchmark_engine.py
    ├── integration/test_valuation_engine.py
    └── unit/{test_models.py,test_pricing.py,test_weighting.py,test_uncertainty.py,test_reliability.py,test_nse_csv.py,test_nse_selection.py,test_nse_yield.py,test_main.py,test_calibration.py,test_invariants.py,test_adversarial_and_scaling.py}
```
