# VALORA
## Probabilistic Valuation and Uncertainty Intelligence Engine

**Yubi Engineering Campus Challenge - Problem 2: Illiquid Asset Valuation and Uncertainty Calibration**

VALORA is an explainable fixed-income valuation and evidence-analysis prototype. It is designed to address sparse and uneven market evidence by selecting comparable observations, assigning transparent weights, measuring evidence quality, and making uncertainty or abstention explicit.

The repository contains two related but distinct workflows:

1. **Core valuation engine:** a modular fixed-rate bullet bond valuation pipeline demonstrated with synthetic observations. It estimates weighted yields, performs seeded weighted bootstrap resampling, discounts annual cash flows, and reports evidence diagnostics.
2. **NSE-backed evidence workflow:** a command-line report using an included snapshot of Indian corporate-bond market data. It selects eligible same-issuer securities using an explicit issuer mapping and estimates a similarity-weighted comparable yield. It does not infer a fair value or confidence interval from aggregate security-level rows.

VALORA is a research and engineering prototype, not a production valuation service or an investment recommendation system.

---

## 1. Problem Definition

Illiquid fixed-income instruments may have few observable transactions. Available observations can differ in maturity, coupon, issuer, credit quality, liquidity, and age. Treating every observation equally can produce misleading estimates and false confidence.

VALORA addresses this problem through:

- Explicit comparable selection and transparent similarity scoring.
- Evidence weighting based on similarity, recency, quality, and liquidity in the core engine.
- Normalized weights and Kish effective sample size.
- Weighted yield estimation and empirical bootstrap dispersion in the core engine.
- Freshness, concentration, effective sample size, and outlier diagnostics.
- Explicit low-evidence and no-evidence outcomes rather than unsupported precision.

## 2. Workflows and Architecture

### A. Core valuation engine

```mermaid
flowchart TD
    A[Valuation request and observations] --> B[Domain validation]
    B --> C[Freshness filtering]
    C --> D[Comparable similarity]
    D --> E[Recency quality and liquidity weighting]
    E --> F[Normalized weights and effective sample size]
    F --> G[Evidence diagnostics]
    G --> H{Usable evidence?}
    H -->|No| I[Abstain without fair value]
    H -->|Yes| J[Weighted yield estimate]
    J --> K[Weighted bootstrap]
    K --> L[Annual bond cash flows]
    L --> M[Discounted price and interval]
    M --> N[Explainable valuation result]
```

### B. NSE-backed evidence workflow

```mermaid
flowchart TD
    A[NSE corporate bond CSV snapshot] --> B[CSV parsing and validation]
    B --> C[Target ISIN lookup]
    C --> D[Explicit issuer mapping]
    D --> E[Same-issuer and eligibility filters]
    E --> F[Coupon and maturity similarity]
    F --> G[Normalized comparable weights]
    G --> H[Weighted comparable YTM and diagnostics]
    H --> I[Text or JSON report]
    H --> J[NO_EVIDENCE or LOW_EVIDENCE status]
```

These workflows share the project's objective of evidence-aware analysis, but their outputs are intentionally different. The NSE report does not feed aggregate security-level rows into the core engine as if they were independent transaction observations.

### Source-code organization

| Path | Responsibility |
|---|---|
| `src/valora/core/` | Domain models, validation, and outcome contracts |
| `src/valora/data/` | Synthetic data and NSE CSV ingestion |
| `src/valora/comparables/` | Comparable selection, similarity, and weighting |
| `src/valora/pricing/` | Cash flows, discounting, and valuation orchestration |
| `src/valora/inference/` | Weighted yield estimation and bootstrap uncertainty |
| `src/valora/reliability/` | Evidence diagnostics and reliability assessment |
| `src/valora/main.py` | Parameterized CLI and NSE evidence report |
| `tests/` | Unit, integration, and benchmark tests |
| `data/raw/` | Included NSE corporate-bond snapshot |

## 3. Methodology

### Core comparable weighting

The raw weight assigned to observation `i` is:

`raw_weight_i = similarity_i * recency_i * quality_i * liquidity_i`

Continuous feature similarity uses a Gaussian function:

`similarity = exp(-0.5 * (difference / scale)^2)`

Recency uses exponential half-life decay. The default half-life is 90 days. Raw weights are normalized to sum to one.

The Kish effective sample size is:

`ESS = 1 / sum(weight_i^2)`

The weighted yield estimate is:

`estimated_yield = sum(weight_i * yield_i)`

The core engine uses seeded weighted empirical bootstrap resampling to measure yield dispersion. Its percentile range is mapped to a price interval through the bond pricing function.

### Bond pricing assumptions

The core pricing model supports fixed-rate bullet bonds with annual coupon payments. It discounts annual coupon cash flows and final principal repayment using an annual effective yield:

`price = sum(cash_flow_t / (1 + yield)^t)`

The current model does not include accrued interest, default and recovery modelling, embedded options, or non-annual coupon schedules.

### NSE comparable selection

The NSE workflow parses the included CSV, validates records, and uses an explicit ISIN-to-issuer mapping. It excludes the target security and applies same-issuer, maturity-gap, and coupon-gap eligibility rules. Eligible securities receive Gaussian maturity and coupon similarity scores, which are normalized for weighted YTM estimation.

Trade counts are retained as metadata. They are not treated as independent observations or used to manufacture a transaction-level confidence interval.

## 4. Evidence Quality and Abstention

The core diagnostic layer evaluates comparable count, effective sample size, observation age, weight concentration, and potential yield outliers using median absolute deviation.

The reliability score is a heuristic diagnostic. It is not a calibrated probability that a valuation is correct.

The system distinguishes:

| Outcome | Interpretation |
|---|---|
| `VALUED` | Configured evidence thresholds are satisfied. |
| `LOW_EVIDENCE` | An indicative result is returned with evidence warnings. |
| `ABSTAINED` | The core engine has no usable positive-weight evidence and returns no valuation. |
| `NO_EVIDENCE` | The NSE workflow has no eligible comparable securities and returns no comparable-yield estimate. |

Potential outliers are flagged rather than silently removed.

## 5. Dataset and Demonstration

The included file is `data/raw/nse_corporate_bond_trades.csv`.

- Source: NSE corporate-bond market reporting.
- Snapshot retrieval date: 2026-12-06.
- Records: 106 ISIN-level aggregate security observations.
- SHA-256: `9bc9a4659431cb6da8b5838e0e9285825627e8fe3a8743161c920def09e29e25`.
- The source provides security-level aggregates, not a complete transaction-level history.

For target ISIN `INE556F08LA4`, the included snapshot produces:

| Measure | Result |
|---|---:|
| Observed target YTM | 8.4100% |
| Eligible same-issuer comparables | 2 |
| Similarity-weighted comparable YTM | 8.3999% |
| Difference from target YTM | -1.01 bps |
| Kish effective sample size | 1.9984 |
| Evidence status | `LOW_EVIDENCE` |

Only two eligible comparables are available, below the default minimum of three. This is an indicative evidence report, not a fair-value conclusion. No confidence interval is reported.

The NSE source is updated according to its publication process; the included CSV is a dated snapshot, not a live market feed.

## 6. Installation and Execution

### Requirements

- Python 3.11
- pip

### Windows PowerShell setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Run the default NSE-backed report

```powershell
python -m valora.main
```

The installed console command is also available:

```powershell
valora-demo
```

### CLI options

```powershell
python -m valora.main --help
```

Examples:

```powershell
python -m valora.main --target-isin INE556F08LA4
python -m valora.main --target-isin INE556F08LG1
python -m valora.main --minimum-comparables 2
python -m valora.main --json
```

Use a custom issuer mapping with `--issuer-map`:

```powershell
python -m valora.main --issuer-map .\issuer_map.json
```

The mapping is a JSON object whose keys are ISINs and whose values are issuer identifiers, for example:

```json
{
  "INE556F08LA4": "SIDBI",
  "INE556F08LG1": "SIDBI",
  "INE556F08KR0": "SIDBI"
}
```

Only add issuer relationships that have been independently verified. The example contains the mappings used for the included SIDBI demonstration.

To use another compatible CSV snapshot:

```powershell
python -m valora.main --data .\data\raw\nse_corporate_bond_trades.csv
```

The CLI supports text and JSON reports. Invalid target identifiers, invalid configuration, and unreadable input files are reported as input errors.

## 7. Docker

Build the image:

```powershell
docker build -t valora .
```

Run the default report:

```powershell
docker run --rm valora
```

The Docker image uses Python 3.11 and includes the project source and included data snapshot.

## 8. Tests and Performance

Run the test suite:

```powershell
pytest -v
```

The verified repository test run contains 104 passing tests, covering domain validation, pricing, comparable weighting, uncertainty, reliability diagnostics, CSV ingestion, NSE selection, no-evidence handling, and integration behaviour.

Run the core-engine microbenchmark:

```powershell
python tests/benchmarks/benchmark_engine.py
```

Recorded benchmark environment and configuration:

- Python 3.11.9
- NumPy 2.2.3
- Windows 10, build 26300
- Five synthetic comparable observations
- 2,000 bootstrap draws per valuation
- 50 warm-up runs and 500 measured runs

| Metric | Result |
|---|---:|
| Mean latency | 1.322 ms |
| Median latency | 1.190 ms |
| P95 latency | 2.124 ms |
| P99 latency | 2.858 ms |
| Throughput | 756.30 valuations/second |

These are local, single-process synthetic microbenchmark results. They exclude interpreter startup and imports. They do not establish production throughput, concurrent-user capacity, real-market accuracy, or prediction-interval coverage.

## 9. Limitations and Future Work

- The core pricing model is limited to fixed-rate bullet bonds with annual coupons.
- The NSE snapshot lacks fields needed for complete cash-flow reconstruction and independent credit or liquidity spread modelling.
- Issuer relationships require explicit, verified mapping.
- The NSE report estimates a comparable yield, not fair value.
- The bootstrap interval is empirical resampling dispersion, not a conformal interval or guaranteed coverage statement.
- The reliability score requires calibration against representative holdout data before probabilistic interpretation.
- The synchronous CLI has not been benchmarked under concurrent serving.
- Broader deployment would require richer historical data, reproducible ingestion, holdout validation, monitoring, and a serving layer.

## 10. Candidate and Repository

- **Candidate:** Naman Shukla
- **Institution:** VIT-AP University
- **Roll Identifier:** 23BCE8831
**Repository:** https://github.com/namanshukl4/valora-illiquid-asset-valuation

---
