from dataclasses import dataclass
from math import isfinite

import numpy as np

from valora.comparables.weighting import WeightingResult
from valora.core.models import TradeObservation


@dataclass(frozen=True)
class BootstrapConfig:
    """Configuration for deterministic weighted empirical resampling."""

    draws: int = 2000
    alpha: float = 0.10
    seed: int = 42

    def __post_init__(self):
        if self.draws < 100:
            raise ValueError("draws must be at least 100")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1")


@dataclass(frozen=True)
class YieldEstimate:
    """Weighted yield estimate, benchmark spread and empirical interval."""

    estimated_yield: float
    benchmark_yield: float
    estimated_spread: float
    lower_yield: float
    upper_yield: float
    lower_spread: float
    upper_spread: float
    bootstrap_draws: int
    alpha: float
    effective_sample_size: float


def estimate_yield_with_uncertainty(
    observations: tuple[TradeObservation, ...],
    weighting: WeightingResult,
    benchmark_yield: float,
    config: BootstrapConfig | None = None,
) -> YieldEstimate:
    """
    Estimate yield and an empirical interval using weighted resampling.

    Each bootstrap replicate samples N observations with replacement from
    the normalized comparable-weight distribution and averages their yields.

    The interval measures empirical resampling dispersion. It is not a
    conformal interval and does not guarantee out-of-sample coverage.
    """
    config = config or BootstrapConfig()

    if not isfinite(benchmark_yield) or benchmark_yield <= -1.0:
        raise ValueError("benchmark_yield must be finite and greater than -1")

    observation_by_id = {
        observation.transaction_id: observation
        for observation in observations
    }

    if len(observation_by_id) != len(observations):
        raise ValueError("Observation transaction IDs must be unique")

    weighted_pairs = []
    for comparable in weighting.comparables:
        observation = observation_by_id.get(comparable.transaction_id)
        if observation is None:
            raise ValueError(
                f"Missing observation for transaction {comparable.transaction_id}"
            )

        weight = comparable.normalized_weight
        if not isfinite(weight) or weight < 0.0:
            raise ValueError("Comparable weights must be finite and non-negative")

        if weight > 0.0:
            weighted_pairs.append((observation.annual_yield, weight))

    if not weighted_pairs:
        raise ValueError("Cannot estimate yield without positive comparable weights")

    yields = np.asarray([item[0] for item in weighted_pairs], dtype=float)
    weights = np.asarray([item[1] for item in weighted_pairs], dtype=float)

    weight_sum = float(weights.sum())
    if not np.isfinite(weight_sum) or weight_sum <= 0.0:
        raise ValueError("Comparable weights must have a positive finite sum")

    probabilities = weights / weight_sum
    estimated_yield = float(np.dot(probabilities, yields))

    rng = np.random.default_rng(config.seed)
    sample_size = len(yields)

    sampled_indices = rng.choice(
        sample_size,
        size=(config.draws, sample_size),
        replace=True,
        p=probabilities,
    )

    bootstrap_estimates = yields[sampled_indices].mean(axis=1)

    tail_percent = 100.0 * config.alpha / 2.0
    lower_yield, upper_yield = np.percentile(
        bootstrap_estimates,
        [tail_percent, 100.0 - tail_percent],
    )

    lower_yield = float(lower_yield)
    upper_yield = float(upper_yield)

    return YieldEstimate(
        estimated_yield=estimated_yield,
        benchmark_yield=benchmark_yield,
        estimated_spread=estimated_yield - benchmark_yield,
        lower_yield=lower_yield,
        upper_yield=upper_yield,
        lower_spread=lower_yield - benchmark_yield,
        upper_spread=upper_yield - benchmark_yield,
        bootstrap_draws=config.draws,
        alpha=config.alpha,
        effective_sample_size=weighting.effective_sample_size,
    )
