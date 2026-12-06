"""Measure VALORA engine and NSE workflow latency and scaling on synthetic/local data.

This is a local, single-process microbenchmark, not a production-scale or
concurrent-serving claim. All timings exclude Python startup and import time
and measure warmed-up execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import platform
import statistics
import time

import numpy as np

from valora.comparables.nse_selection import select_nse_comparables
from valora.comparables.weighting import weight_comparables
from valora.core.models import Bond, TradeObservation, ValuationRequest
from valora.data.nse_csv import NSEBondRecord, NSESnapshot, load_nse_snapshot
from valora.data.synthetic import build_demo_request
from valora.inference.uncertainty import BootstrapConfig, estimate_yield_with_uncertainty
from valora.main import DEFAULT_ISSUER_KEY_BY_ISIN, build_nse_report
from valora.pricing.engine import value_bond


@dataclass(frozen=True)
class BenchmarkStats:
    name: str
    observations: int
    warmup_runs: int
    measured_runs: int
    bootstrap_draws: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    throughput_per_sec: float


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percent / 100)
    return ordered[index]


def _run_timed(
    name: str,
    fn,
    *,
    observations: int,
    warmup_runs: int,
    measured_runs: int,
    bootstrap_draws: int,
) -> BenchmarkStats:
    for _ in range(warmup_runs):
        fn()

    durations_ms: list[float] = []
    for _ in range(measured_runs):
        start = time.perf_counter_ns()
        fn()
        elapsed = time.perf_counter_ns() - start
        durations_ms.append(elapsed / 1_000_000)

    total_seconds = sum(durations_ms) / 1000.0
    throughput = measured_runs / total_seconds if total_seconds > 0 else 0.0
    return BenchmarkStats(
        name=name,
        observations=observations,
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        bootstrap_draws=bootstrap_draws,
        mean_ms=statistics.mean(durations_ms),
        median_ms=statistics.median(durations_ms),
        p95_ms=percentile(durations_ms, 95),
        p99_ms=percentile(durations_ms, 99),
        min_ms=min(durations_ms),
        max_ms=max(durations_ms),
        throughput_per_sec=throughput,
    )


def _build_synthetic_request(n_observations: int, seed: int = 123) -> ValuationRequest:
    rng = np.random.default_rng(seed)
    bond = Bond(
        security_id="BENCH-TARGET",
        issuer="Benchmark Issuer Ltd",
        sector="Infrastructure",
        rating="AA",
        face_value=1000.0,
        coupon_rate=0.08,
        maturity_years=5,
    )
    observations = tuple(
        TradeObservation(
            transaction_id=f"BENCH-TX-{idx:05d}",
            security_id=f"BENCH-COMP-{idx:05d}",
            issuer="Benchmark Issuer Ltd" if idx % 3 == 0 else f"Peer-{idx % 7}",
            sector="Infrastructure" if idx % 4 != 0 else "Power",
            rating="AA" if idx % 5 != 0 else "AA+",
            face_value=1000.0,
            coupon_rate=round(float(np.clip(0.08 + rng.normal(0.0, 0.01), 0.02, 0.15)), 4),
            maturity_years=int(np.clip(5 + rng.integers(-3, 4), 1, 15)),
            annual_yield=float(np.clip(0.088 + rng.normal(0.0, 0.004), 0.01, 0.30)),
            age_days=int(rng.integers(1, 180)),
            liquidity_score=round(float(rng.uniform(0.3, 1.0)), 4),
            quality_score=round(float(rng.uniform(0.5, 1.0)), 4),
        )
        for idx in range(n_observations)
    )
    return ValuationRequest(bond=bond, benchmark_yield=0.065, observations=observations)


def _build_scaled_nse_snapshot(base: NSESnapshot, factor: int = 10) -> tuple[NSESnapshot, dict[str, str]]:
    records: list[NSEBondRecord] = []
    issuer_map: dict[str, str] = {}
    for rep in range(factor):
        for idx, rec in enumerate(base.records):
            if rep == 0:
                isin = rec.isin
            else:
                isin = f"IN{rep:02d}{idx:08d}"
            records.append(
                NSEBondRecord(
                    isin=isin,
                    descriptor=rec.descriptor,
                    weighted_average_price=rec.weighted_average_price,
                    last_trade_price=rec.last_trade_price,
                    weighted_average_yield_pct=rec.weighted_average_yield_pct,
                    last_trade_yield_pct=rec.last_trade_yield_pct,
                    value_crore=rec.value_crore,
                    trade_count=rec.trade_count,
                    parsed_coupon_pct=rec.parsed_coupon_pct,
                    parsed_maturity_date=rec.parsed_maturity_date,
                )
            )
            if rec.isin in DEFAULT_ISSUER_KEY_BY_ISIN:
                issuer_map[isin] = DEFAULT_ISSUER_KEY_BY_ISIN[rec.isin]
    scaled = NSESnapshot(
        source_path=base.source_path,
        source_url=base.source_url,
        retrieved_on=date(2026, 12, 6),
        sha256=base.sha256,
        records=tuple(records),
    )
    return scaled, issuer_map


def _print_stats(stats: BenchmarkStats) -> None:
    print(f"[{stats.name}] (obs={stats.observations}, draws={stats.bootstrap_draws}, "
          f"warmup={stats.warmup_runs}, runs={stats.measured_runs})")
    print(
        f"  Mean: {stats.mean_ms:.3f} ms | Median: {stats.median_ms:.3f} ms | "
        f"P95: {stats.p95_ms:.3f} ms | P99: {stats.p99_ms:.3f} ms | "
        f"Throughput: {stats.throughput_per_sec:.2f} ops/s"
    )


def main() -> None:
    data_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "nse_corporate_bond_trades.csv"
    nse_snapshot = load_nse_snapshot(data_path)
    scaled_snapshot, scaled_map = _build_scaled_nse_snapshot(nse_snapshot, factor=10)

    demo_request = build_demo_request()
    req_100 = _build_synthetic_request(100)
    req_1000 = _build_synthetic_request(1000)
    req_10000 = _build_synthetic_request(10000)

    weighting_5 = weight_comparables(demo_request.bond, demo_request.observations)
    weighting_100 = weight_comparables(req_100.bond, req_100.observations)
    weighting_1000 = weight_comparables(req_1000.bond, req_1000.observations)
    bootstrap_cfg = BootstrapConfig(draws=2000, alpha=0.10, seed=42)

    print("VALORA COMPREHENSIVE PERFORMANCE & SCALING BENCHMARK")
    print("=" * 72)
    print("Python:", platform.python_version())
    print("NumPy:", np.__version__)
    print("Platform:", platform.platform())
    print("Methodology: warmed-up single-process timings; startup & imports excluded.")
    print()

    results = [
        _run_timed(
            "Full core valuation (synthetic 5 comparables)",
            lambda: value_bond(demo_request),
            observations=5,
            warmup_runs=50,
            measured_runs=500,
            bootstrap_draws=2000,
        ),
        _run_timed(
            "Comparable weighting (N=5)",
            lambda: weight_comparables(demo_request.bond, demo_request.observations),
            observations=5,
            warmup_runs=50,
            measured_runs=500,
            bootstrap_draws=0,
        ),
        _run_timed(
            "Comparable weighting (N=100)",
            lambda: weight_comparables(req_100.bond, req_100.observations),
            observations=100,
            warmup_runs=20,
            measured_runs=200,
            bootstrap_draws=0,
        ),
        _run_timed(
            "Comparable weighting (N=1,000)",
            lambda: weight_comparables(req_1000.bond, req_1000.observations),
            observations=1000,
            warmup_runs=10,
            measured_runs=100,
            bootstrap_draws=0,
        ),
        _run_timed(
            "Comparable weighting (N=10,000)",
            lambda: weight_comparables(req_10000.bond, req_10000.observations),
            observations=10000,
            warmup_runs=3,
            measured_runs=20,
            bootstrap_draws=0,
        ),
        _run_timed(
            "Bootstrap inference (N=5, B=2,000)",
            lambda: estimate_yield_with_uncertainty(
                demo_request.observations, weighting_5, demo_request.benchmark_yield, bootstrap_cfg
            ),
            observations=5,
            warmup_runs=50,
            measured_runs=500,
            bootstrap_draws=2000,
        ),
        _run_timed(
            "Bootstrap inference (N=100, B=2,000)",
            lambda: estimate_yield_with_uncertainty(
                req_100.observations, weighting_100, req_100.benchmark_yield, bootstrap_cfg
            ),
            observations=100,
            warmup_runs=10,
            measured_runs=100,
            bootstrap_draws=2000,
        ),
        _run_timed(
            "Bootstrap inference (N=1,000, B=2,000)",
            lambda: estimate_yield_with_uncertainty(
                req_1000.observations, weighting_1000, req_1000.benchmark_yield, bootstrap_cfg
            ),
            observations=1000,
            warmup_runs=5,
            measured_runs=30,
            bootstrap_draws=2000,
        ),
        _run_timed(
            "Full core valuation (N=100, B=2,000)",
            lambda: value_bond(req_100),
            observations=100,
            warmup_runs=10,
            measured_runs=100,
            bootstrap_draws=2000,
        ),
        _run_timed(
            "Full core valuation (N=1,000, B=2,000)",
            lambda: value_bond(req_1000),
            observations=1000,
            warmup_runs=5,
            measured_runs=30,
            bootstrap_draws=2000,
        ),
        _run_timed(
            "NSE comparable selection (106 rows)",
            lambda: select_nse_comparables(nse_snapshot, "INE556F08LA4", DEFAULT_ISSUER_KEY_BY_ISIN),
            observations=len(nse_snapshot.records),
            warmup_runs=20,
            measured_runs=200,
            bootstrap_draws=0,
        ),
        _run_timed(
            "NSE comparable selection (10x scaled, 1,060 rows)",
            lambda: select_nse_comparables(scaled_snapshot, "INE556F08LA4", scaled_map),
            observations=len(scaled_snapshot.records),
            warmup_runs=10,
            measured_runs=100,
            bootstrap_draws=0,
        ),
        _run_timed(
            "Full NSE report generation (CSV parse + select + estimate)",
            lambda: build_nse_report(data_path=data_path),
            observations=len(nse_snapshot.records),
            warmup_runs=5,
            measured_runs=50,
            bootstrap_draws=0,
        ),
    ]

    for item in results:
        _print_stats(item)

    print()
    print("SCALING BOTTLENECK SUMMARY")
    print("-" * 72)
    print(
        "1. Bootstrap resampling allocates an (draws, N) index matrix (Vose alias sampling for N>=32, "
        "np.random.choice for N<32), scaling O(B * N) in time and ~16 MB at N=1,000, B=2,000."
    )
    print(
        "2. Comparable weighting constructs per-observation ComparableWeight dataclasses in Python "
        "and sorts O(N log N); vectorizing similarity scoring helps only if dataclass materialization "
        "is deferred."
    )
    print(
        "3. NSE report generation is dominated by CSV parsing and SHA-256 hashing on each invocation "
        "(linear O(rows)); caching snapshot reads per file digest would eliminate repeated I/O."
    )


if __name__ == "__main__":
    main()
