from dataclasses import dataclass
from math import exp, isfinite, log

from valora.core.models import Bond, TradeObservation


@dataclass(frozen=True)
class WeightingConfig:
    """Transparent assumptions controlling comparable-trade weighting."""

    maturity_scale_years: float = 3.0
    coupon_scale: float = 0.05
    log_face_value_scale: float = 1.0
    recency_half_life_days: float = 90.0
    rating_mismatch_factor: float = 0.65
    sector_mismatch_factor: float = 0.25
    same_issuer_factor: float = 1.05

    def __post_init__(self):
        for name in (
            "maturity_scale_years",
            "coupon_scale",
            "log_face_value_scale",
            "recency_half_life_days",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        for name in (
            "rating_mismatch_factor",
            "sector_mismatch_factor",
            "same_issuer_factor",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or not 0 <= value <= 1.5:
                raise ValueError(f"{name} must be finite and between 0 and 1.5")


@dataclass(frozen=True)
class ComparableWeight:
    """Weight and component-level explanation for one market observation."""

    transaction_id: str
    security_id: str
    similarity: float
    recency: float
    quality: float
    liquidity: float
    raw_weight: float
    normalized_weight: float


@dataclass(frozen=True)
class WeightingResult:
    """Normalized comparable weights and their effective sample size."""

    comparables: tuple[ComparableWeight, ...]
    effective_sample_size: float
    total_observations: int


def _gaussian_similarity(difference: float, scale: float) -> float:
    """Smoothly penalize feature differences without a hard cutoff."""
    return exp(-0.5 * (difference / scale) ** 2)


def _similarity(
    target: Bond,
    observation: TradeObservation,
    config: WeightingConfig,
) -> float:
    sector_factor = (
        1.0
        if target.sector.casefold() == observation.sector.casefold()
        else config.sector_mismatch_factor
    )

    rating_factor = (
        1.0
        if target.rating.casefold() == observation.rating.casefold()
        else config.rating_mismatch_factor
    )

    maturity_factor = _gaussian_similarity(
        abs(target.maturity_years - observation.maturity_years),
        config.maturity_scale_years,
    )

    coupon_factor = _gaussian_similarity(
        abs(target.coupon_rate - observation.coupon_rate),
        config.coupon_scale,
    )

    face_value_difference = abs(log(target.face_value / observation.face_value))
    size_factor = _gaussian_similarity(
        face_value_difference,
        config.log_face_value_scale,
    )

    issuer_factor = (
        config.same_issuer_factor
        if target.issuer.casefold() == observation.issuer.casefold()
        else 1.0
    )

    return (
        sector_factor
        * rating_factor
        * maturity_factor
        * coupon_factor
        * size_factor
        * issuer_factor
    )


def weight_comparables(
    target: Bond,
    observations: tuple[TradeObservation, ...],
    config: WeightingConfig | None = None,
) -> WeightingResult:
    """
    Score and normalize comparable observations.

    A zero total raw weight is represented by all-zero normalized weights.
    The valuation layer can then abstain instead of manufacturing evidence.
    """
    if not observations:
        return WeightingResult(
            comparables=(),
            effective_sample_size=0.0,
            total_observations=0,
        )

    config = config or WeightingConfig()
    target_security_key = target.security_id.strip().casefold()
    scored = []

    for observation in observations:
        if observation.security_id.strip().casefold() == target_security_key:
            continue

        similarity = _similarity(target, observation, config)

        recency = exp(
            -log(2) * observation.age_days / config.recency_half_life_days
        )

        quality = observation.quality_score
        liquidity = observation.liquidity_score

        raw_weight = similarity * recency * quality * liquidity

        scored.append(
            {
                "transaction_id": observation.transaction_id,
                "security_id": observation.security_id,
                "similarity": similarity,
                "recency": recency,
                "quality": quality,
                "liquidity": liquidity,
                "raw_weight": raw_weight,
            }
        )

    if not scored:
        return WeightingResult(
            comparables=(),
            effective_sample_size=0.0,
            total_observations=len(observations),
        )

    total_raw_weight = sum(item["raw_weight"] for item in scored)

    if total_raw_weight > 0:
        normalized = [
            item["raw_weight"] / total_raw_weight for item in scored
        ]
        effective_sample_size = 1.0 / sum(weight**2 for weight in normalized)
    else:
        normalized = [0.0] * len(scored)
        effective_sample_size = 0.0

    results = [
        ComparableWeight(
            **item,
            normalized_weight=normalized_weight,
        )
        for item, normalized_weight in zip(scored, normalized)
    ]

    results.sort(
        key=lambda item: (-item.normalized_weight, item.transaction_id, item.security_id),
    )

    return WeightingResult(
        comparables=tuple(results),
        effective_sample_size=effective_sample_size,
        total_observations=len(observations),
    )
