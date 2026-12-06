"""Measure end-to-end VALORA engine latency on synthetic observations.

This is a local microbenchmark, not a production-scale performance claim.
It measures value_bond() after imports and warm-up have completed.
"""

import platform
import statistics
import time

import numpy as np

from valora.data.synthetic import build_demo_request
from valora.pricing.engine import value_bond


def percentile(values, percent):
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percent / 100)
    return ordered[index]


def main():
    warmup_runs = 50
    measured_runs = 500

    request = build_demo_request()

    print("VALORA ENGINE PERFORMANCE BENCHMARK")
    print("=" * 60)
    print("Workload: synthetic five-comparable bond valuation")
    print("Warm-up runs:", warmup_runs)
    print("Measured runs:", measured_runs)
    print("Bootstrap draws per valuation: 2000")
    print("Python:", platform.python_version())
    print("NumPy:", np.__version__)
    print("Platform:", platform.platform())
    print()

    for _ in range(warmup_runs):
        value_bond(request)

    durations_ms = []

    for _ in range(measured_runs):
        start = time.perf_counter_ns()
        outcome = value_bond(request)
        elapsed = time.perf_counter_ns() - start

        if outcome.status == "ABSTAINED":
            raise RuntimeError("Unexpected abstention in benchmark workload")

        durations_ms.append(elapsed / 1_000_000)

    total_seconds = sum(durations_ms) / 1000
    throughput = measured_runs / total_seconds

    print("MEASURED RESULTS")
    print("-" * 60)
    print(f"Mean latency:       {statistics.mean(durations_ms):.3f} ms")
    print(f"Median latency:     {statistics.median(durations_ms):.3f} ms")
    print(f"P95 latency:        {percentile(durations_ms, 95):.3f} ms")
    print(f"P99 latency:        {percentile(durations_ms, 99):.3f} ms")
    print(f"Minimum latency:    {min(durations_ms):.3f} ms")
    print(f"Maximum latency:    {max(durations_ms):.3f} ms")
    print(f"Throughput:         {throughput:.2f} valuations/second")
    print()
    print("Note: Single-process local microbenchmark on synthetic data.")
    print("Results exclude Python startup and import time.")
    print("They do not establish production or concurrent-user capacity.")


if __name__ == "__main__":
    main()
