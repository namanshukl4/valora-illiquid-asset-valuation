"""Deterministic synthetic fixed-income evaluation datasets with leakage guards.

These datasets are synthetic simulations constructed for out-of-sample
calibration and stress testing. They are NOT real market transactions and do
not establish real-market valuation accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from valora.core.models import Bond, TradeObservation, ValuationRequest


@dataclass(frozen=True)
class SyntheticMarketConfig:
    """Configuration for generating disjoint calibration and evaluation sets."""

    seed: int = 2026
    calibration_targets: int = 80
    test_targets: int = 120
    shifted_targets: int = 60
    benchmark_yield: float = 0.068
    include_sparse_and_abstention_cases: bool = True

    def __post_init__(self) -> None:
        for name in ("seed", "calibration_targets", "test_targets", "shifted_targets"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.calibration_targets < 1 or self.test_targets < 1:
            raise ValueError("calibration_targets and test_targets must be at least 1")
        if (
            isinstance(self.benchmark_yield, bool)
            or not isfinite(self.benchmark_yield)
            or self.benchmark_yield <= -0.99
            or self.benchmark_yield >= 5.0
        ):
            raise ValueError("benchmark_yield must be finite and within (-0.99, 5.0)")


@dataclass(frozen=True)
class SyntheticEvaluationSample:
    """One held-out target bond with its leak-free comparable pool and ground truth."""

    sample_id: str
    partition: str
    regime: str
    issuer_group: str
    valuation_day: int
    maturity_bucket: str
    liquidity_bucket: str
    request: ValuationRequest
    true_yield: float
    observation_days: tuple[int, ...]


@dataclass(frozen=True)
class SyntheticEvaluationDataset:
    """Disjoint calibration, in-distribution test, and regime-shift test partitions."""

    config: SyntheticMarketConfig
    calibration_samples: tuple[SyntheticEvaluationSample, ...]
    test_samples: tuple[SyntheticEvaluationSample, ...]
    shifted_samples: tuple[SyntheticEvaluationSample, ...]
    limitations: tuple[str, ...]


_SECTORS = ("Infrastructure", "Financial Services", "Power", "Manufacturing")
_RATINGS = ("AAA", "AA+", "AA", "A+")
_RATING_SPREAD_BPS = {
    "AAA": 55.0,
    "AA+": 85.0,
    "AA": 120.0,
    "A+": 175.0,
}


def maturity_bucket_label(maturity_years: int) -> str:
    """Classify bond maturity into short, medium, or long buckets."""
    if maturity_years <= 3:
        return "short_1_3y"
    if maturity_years <= 7:
        return "medium_4_7y"
    return "long_8_15y"


def liquidity_bucket_label(mean_liquidity: float) -> str:
    """Classify average pool liquidity into high, medium, or low buckets."""
    if mean_liquidity >= 0.75:
        return "high"
    if mean_liquidity >= 0.45:
        return "medium"
    return "low"


def _true_yield_bps(
    *,
    benchmark_bps: float,
    rating: str,
    sector_offset_bps: float,
    issuer_offset_bps: float,
    maturity_years: int,
    coupon_rate: float,
) -> float:
    slope_bps = 11.0 * (maturity_years ** 0.72)
    coupon_effect_bps = -35.0 * (coupon_rate - 0.08)
    return (
        benchmark_bps
        + _RATING_SPREAD_BPS[rating]
        + sector_offset_bps
        + issuer_offset_bps
        + slope_bps
        + coupon_effect_bps
    )


def _generate_partition(
    *,
    rng: np.random.Generator,
    partition: str,
    regime: str,
    count: int,
    issuer_prefix: str,
    num_issuers: int,
    day_start: int,
    day_end: int,
    benchmark_yield: float,
    noise_scale_bps: float,
    issuer_spread_sd_bps: float,
    liquidity_range: tuple[float, float],
    include_edge_cases: bool,
) -> tuple[SyntheticEvaluationSample, ...]:
    benchmark_bps = benchmark_yield * 10_000.0
    sector_offsets = {
        "Infrastructure": 15.0,
        "Financial Services": 22.0,
        "Power": 10.0,
        "Manufacturing": 28.0,
    }
    issuer_profiles = []
    for idx in range(num_issuers):
        sector = _SECTORS[idx % len(_SECTORS)]
        rating = _RATINGS[(idx // len(_SECTORS)) % len(_RATINGS)]
        issuer_id = f"{issuer_prefix}-ISSUER-{idx:02d}"
        issuer_offset_bps = float(rng.normal(0.0, issuer_spread_sd_bps))
        issuer_profiles.append((issuer_id, sector, rating, issuer_offset_bps))

    samples: list[SyntheticEvaluationSample] = []

    for index in range(count):
        issuer_id, sector, rating, issuer_offset_bps = issuer_profiles[index % num_issuers]
        valuation_day = int(rng.integers(day_start, day_end + 1))

        # Balance maturity buckets evenly so stratified diagnostics are well populated.
        bucket_idx = index % 3
        if bucket_idx == 0:
            maturity_years = int(rng.integers(1, 4))
        elif bucket_idx == 1:
            maturity_years = int(rng.integers(4, 8))
        else:
            maturity_years = int(rng.integers(8, 16))

        coupon_rate = round(float(rng.uniform(0.055, 0.105)), 4)
        target_sec_id = f"{partition.upper()}-BOND-{index:04d}"

        target_bond = Bond(
            security_id=target_sec_id,
            issuer=issuer_id,
            sector=sector,
            rating=rating,
            face_value=1000.0,
            coupon_rate=coupon_rate,
            maturity_years=maturity_years,
        )

        expected_target_bps = _true_yield_bps(
            benchmark_bps=benchmark_bps,
            rating=rating,
            sector_offset_bps=sector_offsets[sector],
            issuer_offset_bps=issuer_offset_bps,
            maturity_years=maturity_years,
            coupon_rate=coupon_rate,
        )
        # Idiosyncratic bond-specific residual unobserved by comparables.
        target_true_bps = expected_target_bps + float(rng.normal(0.0, noise_scale_bps))
        target_true_yield = max(0.005, min(0.50, target_true_bps / 10_000.0))

        # Construct candidate comparable pool respecting temporal ordering (obs_day <= valuation_day)
        # and excluding target_sec_id to guarantee zero self-comparison or future leakage.
        observations: list[TradeObservation] = []
        obs_days: list[int] = []

        if include_edge_cases and index == count - 1:
            # Explicit all-stale edge case -> triggers ABSTAINED.
            pool_size = 3
            for j in range(pool_size):
                age_days = int(rng.integers(400, 600))
                obs_day = valuation_day - age_days
                obs_yield = max(0.005, min(0.50, (expected_target_bps + 25.0) / 10_000.0))
                observations.append(
                    TradeObservation(
                        transaction_id=f"{target_sec_id}-OBS-{j}",
                        security_id=f"{target_sec_id}-COMP-{j}",
                        issuer=issuer_id,
                        sector=sector,
                        rating=rating,
                        face_value=1000.0,
                        coupon_rate=coupon_rate,
                        maturity_years=maturity_years,
                        annual_yield=obs_yield,
                        age_days=age_days,
                        liquidity_score=0.7,
                        quality_score=0.8,
                    )
                )
                obs_days.append(obs_day)
            mean_liq = 0.7
        elif include_edge_cases and index == count - 2:
            # Explicit sparse 1-comparable edge case -> triggers LOW_EVIDENCE.
            age_days = 20
            obs_day = valuation_day - age_days
            obs_yield = max(
                0.005,
                min(0.50, (expected_target_bps + float(rng.normal(0.0, noise_scale_bps))) / 10_000.0),
            )
            observations.append(
                TradeObservation(
                    transaction_id=f"{target_sec_id}-OBS-0",
                    security_id=f"{target_sec_id}-COMP-0",
                    issuer=issuer_id,
                    sector=sector,
                    rating=rating,
                    face_value=1000.0,
                    coupon_rate=coupon_rate,
                    maturity_years=maturity_years,
                    annual_yield=obs_yield,
                    age_days=age_days,
                    liquidity_score=0.30,
                    quality_score=0.65,
                )
            )
            obs_days.append(obs_day)
            mean_liq = 0.30
        else:
            if include_edge_cases and index % 15 == 0:
                pool_size = 2  # Sparse low-evidence pool
            else:
                pool_size = int(rng.integers(4, 11))

            liq_tier = index % 3
            if liq_tier == 0:
                liq_low, liq_high = max(0.75, liquidity_range[0]), liquidity_range[1]
            elif liq_tier == 1:
                liq_low, liq_high = max(0.45, liquidity_range[0]), min(0.74, liquidity_range[1])
            else:
                liq_low, liq_high = liquidity_range[0], min(0.44, liquidity_range[1])
            if liq_low > liq_high:
                liq_low, liq_high = liquidity_range

            liq_scores: list[float] = []
            for j in range(pool_size):
                comp_sec_id = f"{target_sec_id}-COMP-{j}"
                assert comp_sec_id != target_sec_id

                # Mix same-issuer and peer-issuer comparables.
                if j == 0:
                    comp_issuer = issuer_id
                    comp_issuer_offset = issuer_offset_bps
                    comp_sector = sector
                    comp_rating = rating
                else:
                    peer = issuer_profiles[(index + j) % num_issuers]
                    comp_issuer, comp_sector, comp_rating, comp_issuer_offset = peer

                comp_maturity = int(np.clip(maturity_years + int(rng.integers(-2, 3)), 1, 20))
                comp_coupon = round(float(np.clip(coupon_rate + rng.uniform(-0.015, 0.015), 0.02, 0.15)), 4)

                age_days = int(rng.integers(1, 180))
                obs_day = valuation_day - age_days
                assert obs_day <= valuation_day

                liquidity = round(float(rng.uniform(liq_low, liq_high)), 4)
                quality = round(float(rng.uniform(0.60, 0.99)), 4)
                liq_scores.append(liquidity)

                comp_base_bps = _true_yield_bps(
                    benchmark_bps=benchmark_bps,
                    rating=comp_rating,
                    sector_offset_bps=sector_offsets[comp_sector],
                    issuer_offset_bps=comp_issuer_offset,
                    maturity_years=comp_maturity,
                    coupon_rate=comp_coupon,
                )
                obs_noise_sd = noise_scale_bps * (1.35 - 0.5 * liquidity)
                obs_bps = comp_base_bps + float(rng.normal(0.0, obs_noise_sd))

                # Inject occasional controlled outlier when pool_size >= 5.
                if include_edge_cases and pool_size >= 5 and j == pool_size - 1 and index % 17 == 0:
                    obs_bps += float(rng.choice([-1.0, 1.0])) * 260.0

                obs_yield = max(0.005, min(0.50, obs_bps / 10_000.0))
                observations.append(
                    TradeObservation(
                        transaction_id=f"{target_sec_id}-OBS-{j}",
                        security_id=comp_sec_id,
                        issuer=comp_issuer,
                        sector=comp_sector,
                        rating=comp_rating,
                        face_value=1000.0,
                        coupon_rate=comp_coupon,
                        maturity_years=comp_maturity,
                        annual_yield=obs_yield,
                        age_days=age_days,
                        liquidity_score=liquidity,
                        quality_score=quality,
                    )
                )
                obs_days.append(obs_day)
            mean_liq = float(np.mean(liq_scores))

        request = ValuationRequest(
            bond=target_bond,
            benchmark_yield=benchmark_yield,
            observations=tuple(observations),
        )
        samples.append(
            SyntheticEvaluationSample(
                sample_id=target_sec_id,
                partition=partition,
                regime=regime,
                issuer_group=issuer_id,
                valuation_day=valuation_day,
                maturity_bucket=maturity_bucket_label(maturity_years),
                liquidity_bucket=liquidity_bucket_label(mean_liq),
                request=request,
                true_yield=target_true_yield,
                observation_days=tuple(obs_days),
            )
        )

    return tuple(samples)


def generate_synthetic_evaluation_dataset(
    config: SyntheticMarketConfig | None = None,
) -> SyntheticEvaluationDataset:
    """Generate deterministic calibration, test, and regime-shift partitions.

    Issuer groups and valuation time windows are strictly disjoint across
    partitions to prevent cross-partition issuer or temporal leakage.
    """
    config = config or SyntheticMarketConfig()
    rng = np.random.default_rng(config.seed)

    calibration_samples = _generate_partition(
        rng=rng,
        partition="calibration",
        regime="baseline",
        count=config.calibration_targets,
        issuer_prefix="CAL",
        num_issuers=10,
        day_start=1,
        day_end=180,
        benchmark_yield=config.benchmark_yield,
        noise_scale_bps=18.0,
        issuer_spread_sd_bps=14.0,
        liquidity_range=(0.25, 0.98),
        include_edge_cases=config.include_sparse_and_abstention_cases,
    )

    test_samples = _generate_partition(
        rng=rng,
        partition="test",
        regime="baseline",
        count=config.test_targets,
        issuer_prefix="TEST",
        num_issuers=12,
        day_start=181,
        day_end=360,
        benchmark_yield=config.benchmark_yield,
        noise_scale_bps=18.0,
        issuer_spread_sd_bps=14.0,
        liquidity_range=(0.25, 0.98),
        include_edge_cases=config.include_sparse_and_abstention_cases,
    )

    shifted_samples = _generate_partition(
        rng=rng,
        partition="shifted_test",
        regime="stressed_shift",
        count=config.shifted_targets,
        issuer_prefix="SHIFT",
        num_issuers=8,
        day_start=361,
        day_end=450,
        benchmark_yield=config.benchmark_yield,
        noise_scale_bps=42.0,
        issuer_spread_sd_bps=32.0,
        liquidity_range=(0.15, 0.65),
        include_edge_cases=config.include_sparse_and_abstention_cases,
    )

    return SyntheticEvaluationDataset(
        config=config,
        calibration_samples=calibration_samples,
        test_samples=test_samples,
        shifted_samples=shifted_samples,
        limitations=(
            "Dataset is synthetically generated and is NOT evidence of real-market coverage or valuation accuracy.",
            "Targets within each partition share a finite set of synthetic issuer profiles, introducing within-issuer correlation rather than strict i.i.d. exchangeability.",
            "Because clustered issuer profiles violate strict exchangeability, empirical coverage on this synthetic benchmark does not establish a formal finite-sample distribution-free guarantee.",
            "Stressed regime-shift samples alter spread dispersion and liquidity to demonstrate coverage degradation under distribution shift.",
        ),
    )
