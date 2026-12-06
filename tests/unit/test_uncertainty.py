import pytest

from valora.comparables.weighting import weight_comparables
from valora.core.models import Bond, TradeObservation
from valora.inference.uncertainty import (
    BootstrapConfig,
    estimate_yield_with_uncertainty,
)


def make_bond():
    return Bond(
        security_id="TARGET",
        issuer="Target Finance",
        sector="Financial Services",
        rating="AA",
        face_value=1000.0,
        coupon_rate=0.08,
        maturity_years=5,
    )


def make_observation(transaction_id, annual_yield, **overrides):
    data = {
        "transaction_id": transaction_id,
        "security_id": f"SEC-{transaction_id}",
        "issuer": "Comparable Finance",
        "sector": "Financial Services",
        "rating": "AA",
        "face_value": 1000.0,
        "coupon_rate": 0.08,
        "maturity_years": 5,
        "annual_yield": annual_yield,
        "age_days": 0,
        "liquidity_score": 1.0,
        "quality_score": 1.0,
    }
    data.update(overrides)
    return TradeObservation(**data)


def make_observations():
    return (
        make_observation("TX-1", 0.08),
        make_observation("TX-2", 0.10),
        make_observation("TX-3", 0.12),
    )


def estimate(observations, benchmark=0.06, config=None):
    weighting = weight_comparables(make_bond(), observations)
    return estimate_yield_with_uncertainty(
        observations=observations,
        weighting=weighting,
        benchmark_yield=benchmark,
        config=config,
    )


def test_weighted_yield_estimate_is_correct_for_equal_weights():
    observations = make_observations()

    result = estimate(observations)

    assert result.estimated_yield == pytest.approx(0.10)


def test_spread_is_estimated_yield_minus_benchmark():
    result = estimate(make_observations(), benchmark=0.06)

    assert result.estimated_spread == pytest.approx(0.04)


def test_bootstrap_interval_is_ordered():
    result = estimate(make_observations())

    assert result.lower_yield <= result.upper_yield


def test_spread_interval_matches_yield_interval():
    result = estimate(make_observations(), benchmark=0.06)

    assert result.lower_spread == pytest.approx(result.lower_yield - 0.06)
    assert result.upper_spread == pytest.approx(result.upper_yield - 0.06)


def test_bootstrap_is_deterministic_for_same_seed():
    observations = make_observations()
    first = estimate(observations, config=BootstrapConfig(seed=123))
    second = estimate(observations, config=BootstrapConfig(seed=123))

    assert first == second


def test_identical_comparable_yields_produce_zero_width_interval():
    observations = (
        make_observation("TX-1", 0.09),
        make_observation("TX-2", 0.09),
        make_observation("TX-3", 0.09),
    )

    result = estimate(observations)

    assert result.estimated_yield == pytest.approx(0.09)
    assert result.lower_yield == pytest.approx(0.09)
    assert result.upper_yield == pytest.approx(0.09)


def test_single_positive_weight_comparable_produces_its_yield():
    observations = (
        make_observation("TX-1", 0.11),
        make_observation("TX-2", 0.15, quality_score=0.0),
    )

    result = estimate(observations)

    assert result.estimated_yield == pytest.approx(0.11)
    assert result.lower_yield == pytest.approx(0.11)
    assert result.upper_yield == pytest.approx(0.11)


def test_zero_weight_evidence_is_rejected():
    observations = (
        make_observation("TX-1", 0.09, quality_score=0.0),
        make_observation("TX-2", 0.10, liquidity_score=0.0),
    )
    weighting = weight_comparables(make_bond(), observations)

    with pytest.raises(ValueError, match="positive comparable weights"):
        estimate_yield_with_uncertainty(observations, weighting, 0.06)


def test_missing_observation_for_weight_is_rejected():
    observations = make_observations()
    weighting = weight_comparables(make_bond(), observations)

    with pytest.raises(ValueError, match="Missing observation"):
        estimate_yield_with_uncertainty(
            observations[:2],
            weighting,
            0.06,
        )


def test_invalid_bootstrap_draw_count_is_rejected():
    with pytest.raises(ValueError):
        BootstrapConfig(draws=50)


def test_invalid_alpha_is_rejected():
    with pytest.raises(ValueError):
        BootstrapConfig(alpha=1.0)


def test_invalid_benchmark_yield_is_rejected():
    observations = make_observations()
    weighting = weight_comparables(make_bond(), observations)

    with pytest.raises(ValueError, match="benchmark_yield"):
        estimate_yield_with_uncertainty(
            observations,
            weighting,
            float("nan"),
        )


def test_alias_bootstrap_path_for_larger_pools_is_deterministic_and_ordered():
    observations = tuple(
        make_observation(f"TX-{i:03d}", 0.08 + 0.0005 * (i % 10), age_days=i)
        for i in range(48)
    )
    first = estimate(observations, config=BootstrapConfig(draws=1000, seed=77))
    second = estimate(observations, config=BootstrapConfig(draws=1000, seed=77))
    assert first == second
    assert first.lower_yield <= first.estimated_yield <= first.upper_yield
