# VALORA
## Probabilistic Valuation & Uncertainty Intelligence Engine

**Problem 2 â€” Illiquid Asset Valuation & Uncertainty Calibration**

VALORA is an explainable valuation engine for illiquid fixed-income assets. It estimates the fair value of a fixed-rate bullet bond using weighted comparable transaction observations, benchmark-relative yield estimation, bootstrap uncertainty analysis, and evidence-quality diagnostics.

The system is designed to avoid false precision. When evidence is insufficient or unusable, it reports low evidence or abstains instead of manufacturing a valuation.

> **Scope:** The current implementation supports fixed-rate bullet bonds with annual coupon payments. The included demonstration data is synthetic and must not be interpreted as real market data.

---

## 1. Problem Definition

Illiquid assets often have sparse, stale, heterogeneous, or unreliable transaction observations. Conventional valuation based on a small number of transactions can overstate confidence.

VALORA addresses this by:

- Ranking comparable observations using transparent similarity factors.
- Adjusting evidence weights for recency, quality, and liquidity.
- Estimating a weighted market yield and benchmark-relative spread.
- Quantifying yield dispersion using deterministic weighted bootstrap resampling.
- Evaluating evidence concentration, freshness, effective sample size, and potential outliers.
- Returning an explicit low-evidence or abstention status when evidence is inadequate.

---

## 2. System Architecture

VALORA follows a modular valuation pipeline. Each stage transforms market evidence into an explainable valuation, while an independent evidence-quality layer determines whether the system should return a valuation or abstain.

```mermaid
flowchart TD
    A(["VALUATION REQUEST<br/>Target bond + market observations"])

    subgraph INPUT["01 | INPUT & VALIDATION"]
        B["Core Domain Models<br/>Pydantic validation<br/>Input constraints & invariants"]
        C["Freshness Filter<br/>Separate stale observations"]
    end

    subgraph EVIDENCE["02 | MARKET EVIDENCE"]
        D["Comparable Matching<br/>Sector Â· Rating Â· Maturity<br/>Coupon Â· Face value"]
        E["Evidence Weighting<br/>Similarity Ã— Recency<br/>Quality Ã— Liquidity"]
        F["Normalized Weights<br/>Effective Sample Size"]
    end

    subgraph QUALITY["03 | RELIABILITY GATE"]
        G["Evidence Diagnostics<br/>Freshness Â· Concentration<br/>Outlier detection"]
        H{"Sufficient<br/>usable evidence?"}
    end

    subgraph VALUATION["04 | VALUATION & UNCERTAINTY"]
        I["Weighted Yield Estimation"]
        J["Bootstrap Resampling<br/>Empirical yield interval"]
        K["Bond Cash Flow Engine<br/>Annual coupon + principal"]
        L["Discounted Fair Value<br/>Price uncertainty interval"]
    end

    M(["VALUATION REPORT<br/>Fair value Â· Yield Â· Spread<br/>Interval Â· Explanation"])
    N(["ABSTAINED<br/>No fabricated fair value<br/>Evidence failure reasons"])

    A --> B --> C --> D --> E --> F --> G --> H
    H -->|Yes| I
    I --> J --> K --> L --> M
    H -->|No| N

    classDef input fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:1.5px
    classDef evidence fill:#ede9fe,stroke:#7c3aed,color:#3b0764,stroke-width:1.5px
    classDef quality fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:1.5px
    classDef valuation fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:1.5px
    classDef output fill:#cffafe,stroke:#0891b2,color:#164e63,stroke-width:2px
    classDef stop fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-width:2px

    class A,B,C input
    class D,E,F evidence
    class G,H quality
    class I,J,K,L valuation
    class M output
    class N stop

    style INPUT fill:#eff6ff,stroke:#93c5fd
    style EVIDENCE fill:#f5f3ff,stroke:#c4b5fd
    style QUALITY fill:#fffbeb,stroke:#fcd34d
    style VALUATION fill:#f0fdf4,stroke:#86efac
```

### Source-code organization

| Module | Responsibility |
|---|---|
| `core/` | Domain models, validation and outcome contracts |
| `data/` | Synthetic demonstration dataset |
| `comparables/` | Similarity scoring and normalized weighting |
| `pricing/` | Cash-flow generation, discounting and orchestration |
| `inference/` | Weighted yield estimation and bootstrap uncertainty |
| `reliability/` | Evidence diagnostics and abstention decisions |
| `main.py` | Runnable command-line demonstration |

---

## 3. Valuation Methodology

### 3.1 Comparable Weighting

Each observation receives a raw weight:

`raw_weight = similarity Ã— recency Ã— quality Ã— liquidity`

Similarity combines:

- Sector match.
- Credit-rating match.
- Maturity similarity.
- Coupon similarity.
- Face-value similarity.
- A small same-issuer adjustment.

Continuous feature differences use Gaussian similarity:

`similarity_component = exp(-0.5 Ã— (difference / scale)^2)`

Recency uses exponential half-life decay:

`recency = exp(-ln(2) Ã— age_days / half_life_days)`

The default recency half-life is 90 days.

Raw weights are normalized to sum to one. Effective sample size is calculated using the Kish formula:

`ESS = 1 / sum(normalized_weight_i^2)`

This helps distinguish the number of observations from the amount of effectively distributed evidence.

### 3.2 Yield and Spread Estimation

The estimated yield is the normalized weighted average of comparable transaction yields:

`estimated_yield = sum(weight_i Ã— yield_i)`

The benchmark-relative spread is:

`spread = estimated_yield - benchmark_yield`

### 3.3 Uncertainty Estimation

A seeded weighted empirical bootstrap samples comparable yields with replacement according to normalized weights. The configured number of bootstrap replicates is 2,000 by default.

The percentile range is transformed into a bond-price interval using inverse price-yield sensitivity.

**Important:** This interval measures empirical resampling dispersion. It is not a conformal prediction interval and does not establish guaranteed out-of-sample coverage.

### 3.4 Bond Pricing

Annual coupon cash flows and final principal repayment are discounted using a single annual effective yield:

`price = sum(cash_flow_t / (1 + yield)^t)`

The current model assumes:

- Annual coupon payments.
- Bullet principal repayment at maturity.
- No accrued interest.
- No default or recovery modelling.
- No embedded options.

### 3.5 Reliability and Abstention

The diagnostic layer evaluates:

- Minimum fresh comparable count.
- Effective sample size.
- Maximum comparable weight share.
- Observation age.
- Potential yield outliers using median absolute deviation.

The reliability score is a transparent heuristic, **not a probability that the valuation is correct**.

Possible outcomes:

| Status | Meaning |
|---|---|
| `VALUED` | Evidence satisfies configured thresholds. |
| `LOW_EVIDENCE` | An indicative valuation is returned with warnings. |
| `ABSTAINED` | No usable positive-weight evidence exists; no fair value is returned. |

Potential outliers are flagged, not silently removed.

---

## 4. Installation

### Requirements

- Python 3.11
- pip

### Setup

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

---

## 5. Run the Demonstration

From the repository root:

```powershell
python -m valora.main
```

Alternatively, run `valora-demo` after installing the project.

The default command loads the included NSE corporate-bond snapshot and produces an evidence report.

For target ISIN `INE556F08LA4`, the report identifies:
- Observed target YTM: 8.4100%.
- Two eligible same-issuer comparables.
- Similarity-weighted comparable YTM: 8.3999%.
- Difference: -1.01 basis points.
- Effective sample size: 1.9984.
- Evidence status: LOW_EVIDENCE.

The report includes the snapshot retrieval date, SHA-256 fingerprint, comparable details, rejection reasons and data limitations. It does not report a confidence interval because the source contains aggregate security-level observations, not independent transaction-level records.

The modular core valuation engine and its synthetic benchmark are separate from this NSE-backed CLI workflow. Synthetic observations are illustrative, not real market transactions.

---

## 6. Run Tests

Execute the complete test suite:

```powershell
pytest -v
```

The test suite covers:

- Domain validation.
- Bond pricing and mathematical invariants.
- Comparable weighting.
- Uncertainty estimation.
- Reliability diagnostics.
- Explicit abstention.
- End-to-end valuation integration.

---

## 7. Performance Benchmark

Run the local benchmark:

```powershell
python tests/benchmarks/benchmark_engine.py
```

### Measured Environment

- Python 3.11.9
- NumPy 2.2.3
- Windows 10 (build 26300)
- Five synthetic comparable observations
- 2,000 bootstrap draws per valuation
- 50 warm-up runs
- 500 measured runs

### Observed Results

| Metric | Result |
|---|---:|
| Mean latency | 1.322 ms |
| Median latency | 1.190 ms |
| P95 latency | 2.124 ms |
| P99 latency | 2.858 ms |
| Throughput | 756.30 valuations/second |

These are local, single-process microbenchmark results. They exclude interpreter startup and imports.

They do not establish production throughput, concurrent-user capacity, or real-market valuation accuracy.

---

## 8. Engineering Considerations and Limitations

- Input domain objects are immutable and validated.
- Duplicate transaction identifiers are rejected.
- Comparable weights are normalized before estimation.
- Stale observations are excluded before valuation.
- Bootstrap randomness is controlled by a configurable seed.
- No-positive-evidence cases explicitly abstain.
- The current model does not estimate credit and liquidity spread components separately.
- The reliability score is heuristic and requires empirical calibration before probabilistic interpretation.
- Real-world calibration requires representative historical transactions, suitable holdout data, and coverage evaluation.
- The implementation is a focused fixed-income prototype, not a general-purpose valuation platform.

---

## 9. Repository and Candidate Details

**GitHub Repository:**
https://github.com/namanshukl4/valora-illiquid-asset-valuation

**Candidate:** Naman Shukla
**Institution:** VIT-AP University
**Roll Identifier:** 23BCE8831
