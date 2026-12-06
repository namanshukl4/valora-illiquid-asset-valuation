from dataclasses import dataclass

from valora.comparables.weighting import (
    WeightingConfig,
    weight_comparables,
)
from valora.core.models import ValuationRequest, ValuationResult
from valora.core.outcomes import ValuationOutcome
from valora.inference.uncertainty import (
    BootstrapConfig,
    estimate_yield_with_uncertainty,
)
from valora.pricing.discounting import price_bond
from valora.reliability.diagnostics import (
    ReliabilityConfig,
    assess_reliability,
)


@dataclass(frozen=True)
class ValuationEngineConfig:
    """Configuration for the complete valuation workflow."""

    weighting: WeightingConfig = WeightingConfig()
    reliability: ReliabilityConfig = ReliabilityConfig()
    bootstrap: BootstrapConfig = BootstrapConfig()


def value_bond(
    request: ValuationRequest,
    config: ValuationEngineConfig | None = None,
) -> ValuationOutcome:
    """
    Estimate a fixed-rate bullet bond's fair value from comparable trades.

    Stale observations are excluded before weighting and yield estimation.
    Insufficient but non-zero evidence produces LOW_EVIDENCE.
    No positive-weight evidence produces an explicit ABSTAINED outcome.
    """
    config = config or ValuationEngineConfig()
    target_security_key = request.bond.security_id.strip().casefold()

    non_self_observations = tuple(
        observation
        for observation in request.observations
        if observation.security_id.strip().casefold() != target_security_key
    )
    self_excluded_count = len(request.observations) - len(non_self_observations)

    fresh_observations = tuple(
        observation
        for observation in non_self_observations
        if observation.age_days <= config.reliability.max_observation_age_days
    )

    stale_count = len(non_self_observations) - len(fresh_observations)

    weighting = weight_comparables(
        request.bond,
        fresh_observations,
        config.weighting,
    )

    assessment = assess_reliability(
        request.observations,
        weighting,
        config.reliability,
    )

    reasons = list(assessment.reasons)

    if self_excluded_count:
        reasons.append(
            f"{self_excluded_count} target self-observation(s) were excluded "
            "before comparable weighting."
        )

    if stale_count:
        reasons.append(
            f"{stale_count} stale observation(s) were excluded "
            "before comparable weighting."
        )

    if assessment.status == "ABSTAINED":
        return ValuationOutcome(
            status="ABSTAINED",
            valuation=None,
            reliability_score=assessment.reliability_score,
            reasons=tuple(reasons),
        )

    yield_estimate = estimate_yield_with_uncertainty(
        fresh_observations,
        weighting,
        request.benchmark_yield,
        config.bootstrap,
    )

    fair_value = price_bond(
        request.bond,
        yield_estimate.estimated_yield,
    )

    # Bond prices move inversely to yields:
    # the upper yield bound gives the lower price bound.
    lower_price = price_bond(
        request.bond,
        yield_estimate.upper_yield,
    )
    upper_price = price_bond(
        request.bond,
        yield_estimate.lower_yield,
    )

    reasons.append(
        "Yield uncertainty uses weighted empirical bootstrap resampling; "
        "the interval is not a guarantee of out-of-sample coverage."
    )

    valuation = ValuationResult(
        security_id=request.bond.security_id,
        estimated_yield=yield_estimate.estimated_yield,
        benchmark_yield=request.benchmark_yield,
        estimated_spread=yield_estimate.estimated_spread,
        fair_value=fair_value,
        lower_bound=lower_price,
        upper_bound=upper_price,
        comparable_count=assessment.usable_comparable_count,
        effective_comparable_count=assessment.effective_sample_size,
        reliability_score=assessment.reliability_score,
        status=assessment.status,
        explanation=tuple(reasons),
    )

    return ValuationOutcome(
        status=assessment.status,
        valuation=valuation,
        reliability_score=assessment.reliability_score,
        reasons=tuple(reasons),
    )
