from dataclasses import dataclass
from math import isfinite
from statistics import median
from typing import Literal

from valora.comparables.weighting import WeightingResult
from valora.core.models import TradeObservation


@dataclass(frozen=True)
class ReliabilityConfig:
    """Configurable evidence thresholds and diagnostic assumptions."""

    min_comparables: int = 3
    min_effective_sample_size: float = 2.0
    max_observation_age_days: int = 365
    max_weight_share: float = 0.75
    outlier_mad_threshold: float = 3.5

    def __post_init__(self):
        if (
            isinstance(self.min_comparables, bool)
            or not isinstance(self.min_comparables, int)
            or self.min_comparables < 1
        ):
            raise ValueError("min_comparables must be at least 1")
        if (
            isinstance(self.min_effective_sample_size, bool)
            or not isfinite(self.min_effective_sample_size)
            or self.min_effective_sample_size <= 0
        ):
            raise ValueError("min_effective_sample_size must be positive")
        if (
            isinstance(self.max_observation_age_days, bool)
            or not isinstance(self.max_observation_age_days, int)
            or self.max_observation_age_days < 0
        ):
            raise ValueError("max_observation_age_days cannot be negative")
        if (
            isinstance(self.max_weight_share, bool)
            or not isfinite(self.max_weight_share)
            or not 0 < self.max_weight_share <= 1
        ):
            raise ValueError("max_weight_share must be in (0, 1]")
        if (
            isinstance(self.outlier_mad_threshold, bool)
            or not isfinite(self.outlier_mad_threshold)
            or self.outlier_mad_threshold <= 0
        ):
            raise ValueError("outlier_mad_threshold must be positive")


@dataclass(frozen=True)
class ReliabilityAssessment:
    """Evidence diagnostics and a non-probabilistic reliability heuristic."""

    status: Literal["VALUED", "LOW_EVIDENCE", "ABSTAINED"]
    reliability_score: float
    usable_comparable_count: int
    effective_sample_size: float
    maximum_weight_share: float
    maximum_observation_age_days: int
    outlier_transaction_ids: tuple[str, ...]
    reasons: tuple[str, ...]


def assess_reliability(
    observations: tuple[TradeObservation, ...],
    weighting: WeightingResult,
    config: ReliabilityConfig | None = None,
) -> ReliabilityAssessment:
    """
    Assess evidence quality without changing or removing observations.

    The reliability score is a transparent heuristic, not a calibrated
    probability that the valuation is correct.
    """
    config = config or ReliabilityConfig()

    observation_by_id = {
        observation.transaction_id: observation
        for observation in observations
    }

    if len(observation_by_id) != len(observations):
        raise ValueError("Observation transaction IDs must be unique")

    weighted_observations = []
    seen_ids = set()

    for comparable in weighting.comparables:
        transaction_id = comparable.transaction_id

        if transaction_id in seen_ids:
            raise ValueError("Weighting result contains duplicate transaction IDs")
        seen_ids.add(transaction_id)

        observation = observation_by_id.get(transaction_id)
        if observation is None:
            raise ValueError(
                f"Missing observation for transaction {transaction_id}"
            )

        weight = comparable.normalized_weight
        if not 0 <= weight <= 1:
            raise ValueError("Comparable weights must be between 0 and 1")

        if weight > 0:
            weighted_observations.append((observation, weight))

    if not weighted_observations:
        return ReliabilityAssessment(
            status="ABSTAINED",
            reliability_score=0.0,
            usable_comparable_count=0,
            effective_sample_size=0.0,
            maximum_weight_share=0.0,
            maximum_observation_age_days=0,
            outlier_transaction_ids=(),
            reasons=("No positive-weight comparable evidence is available.",),
        )

    fresh = [
        (observation, weight)
        for observation, weight in weighted_observations
        if observation.age_days <= config.max_observation_age_days
    ]

    maximum_age = max(
        observation.age_days
        for observation, _ in weighted_observations
    )
    maximum_weight = max(weight for _, weight in weighted_observations)

    reasons = []

    if not fresh:
        reasons.append("All positive-weight observations exceed the age limit.")

    fresh_count = len(fresh)

    if fresh:
        fresh_weight_sum = sum(weight for _, weight in fresh)
        fresh_probabilities = [
            weight / fresh_weight_sum for _, weight in fresh
        ]
        effective_sample_size = 1.0 / sum(
            probability**2 for probability in fresh_probabilities
        )
    else:
        effective_sample_size = 0.0

    if fresh_count < config.min_comparables:
        reasons.append(
            f"Only {fresh_count} fresh comparables; "
            f"{config.min_comparables} required."
        )

    if effective_sample_size < config.min_effective_sample_size:
        reasons.append(
            f"Effective sample size {effective_sample_size:.2f} is below "
            f"{config.min_effective_sample_size:.2f}."
        )

    if maximum_weight > config.max_weight_share:
        reasons.append(
            f"One comparable contributes {maximum_weight:.1%} of total weight."
        )

    yields = [observation.annual_yield for observation, _ in fresh]
    outlier_ids = []

    if len(yields) >= 3:
        center = median(yields)
        absolute_deviations = [abs(value - center) for value in yields]
        mad = median(absolute_deviations)

        if mad > 0:
            robust_scale = 1.4826 * mad
            for (observation, _), value in zip(fresh, yields):
                if abs(value - center) / robust_scale > config.outlier_mad_threshold:
                    outlier_ids.append(observation.transaction_id)

    if outlier_ids:
        reasons.append(
            f"Potential yield outliers detected: {', '.join(outlier_ids)}."
        )

    evidence_ratio = min(
        1.0, fresh_count / config.min_comparables
    )
    effective_ratio = min(
        1.0,
        effective_sample_size / config.min_effective_sample_size,
    )
    concentration_score = max(0.0, 1.0 - maximum_weight)
    recency_score = max(
        0.0,
        1.0 - maximum_age / max(config.max_observation_age_days, 1),
    )

    reliability_score = (
        0.35 * evidence_ratio
        + 0.30 * effective_ratio
        + 0.20 * concentration_score
        + 0.15 * recency_score
    )

    if outlier_ids:
        reliability_score *= 0.85

    reliability_score = min(1.0, max(0.0, reliability_score))

    if not fresh:
        status = "ABSTAINED"
    elif (
        fresh_count < config.min_comparables
        or effective_sample_size < config.min_effective_sample_size
        or maximum_weight > config.max_weight_share
    ):
        status = "LOW_EVIDENCE"
    else:
        status = "VALUED"

    if not reasons:
        reasons.append("Evidence meets the configured reliability thresholds.")

    return ReliabilityAssessment(
        status=status,
        reliability_score=reliability_score,
        usable_comparable_count=fresh_count,
        effective_sample_size=effective_sample_size,
        maximum_weight_share=maximum_weight,
        maximum_observation_age_days=maximum_age,
        outlier_transaction_ids=tuple(outlier_ids),
        reasons=tuple(reasons),
    )
