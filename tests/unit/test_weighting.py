import pytest

from valora.comparables.weighting import (
    WeightingConfig,
    weight_comparables,
)
from valora.core.models import Bond, TradeObservation


def make_bond(**overrides):
    data = {
        "security_id": "TARGET",
        "issuer": "Target Finance",
        "sector": "Financial Services",
        "rating": "AA",
        "face_value": 1000.0,
        "coupon_rate": 0.08,
        "maturity_years": 5,
    }
    data.update(overrides)
    return Bond(**data)


def make_observation(**overrides):
    data = {
        "transaction_id": "TX-001",
        "security_id": "COMP-001",
        "issuer": "Comparable Finance",
        "sector": "Financial Services",
        "rating": "AA",
        "face_value": 1000.0,
        "coupon_rate": 0.08,
        "maturity_years": 5,
        "annual_yield": 0.09,
        "age_days": 0,
        "liquidity_score": 1.0,
        "quality_score": 1.0,
    }
    data.update(overrides)
    return TradeObservation(**data)


def test_weights_sum_to_one():
    observations = (
        make_observation(transaction_id="TX-1"),
        make_observation(
            transaction_id="TX-2",
            age_days=30,
            quality_score=0.8,
        ),
        make_observation(
            transaction_id="TX-3",
            age_days=60,
            liquidity_score=0.5,
        ),
    )

    result = weight_comparables(make_bond(), observations)

    assert sum(item.normalized_weight for item in result.comparables) == pytest.approx(1.0)


def test_identical_comparable_gets_higher_similarity():
    target = make_bond()

    exact = make_observation(transaction_id="EXACT")
    distant = make_observation(
        transaction_id="DISTANT",
        maturity_years=10,
        coupon_rate=0.15,
        sector="Healthcare",
        rating="BBB",
    )

    result = weight_comparables(target, (exact, distant))
    weights = {item.transaction_id: item for item in result.comparables}

    assert weights["EXACT"].similarity > weights["DISTANT"].similarity
    assert weights["EXACT"].normalized_weight > weights["DISTANT"].normalized_weight


def test_older_trade_gets_lower_recency_weight():
    observations = (
        make_observation(transaction_id="NEW", age_days=0),
        make_observation(transaction_id="OLD", age_days=90),
    )

    result = weight_comparables(make_bond(), observations)
    weights = {item.transaction_id: item for item in result.comparables}

    assert weights["NEW"].recency == pytest.approx(1.0)
    assert weights["OLD"].recency == pytest.approx(0.5)
    assert weights["NEW"].normalized_weight > weights["OLD"].normalized_weight


def test_quality_and_liquidity_reduce_raw_weight():
    observations = (
        make_observation(transaction_id="HIGH"),
        make_observation(
            transaction_id="LOW",
            quality_score=0.5,
            liquidity_score=0.5,
        ),
    )

    result = weight_comparables(make_bond(), observations)
    weights = {item.transaction_id: item for item in result.comparables}

    assert weights["LOW"].raw_weight < weights["HIGH"].raw_weight


def test_effective_sample_size_for_equal_weights():
    observations = tuple(
        make_observation(transaction_id=f"TX-{index}")
        for index in range(4)
    )

    result = weight_comparables(make_bond(), observations)

    assert result.effective_sample_size == pytest.approx(4.0)


def test_effective_sample_size_is_one_for_one_dominant_trade():
    observations = (
        make_observation(transaction_id="DOMINANT"),
        make_observation(
            transaction_id="ZERO",
            quality_score=0.0,
        ),
    )

    result = weight_comparables(make_bond(), observations)

    assert result.effective_sample_size == pytest.approx(1.0)


def test_zero_evidence_returns_zero_weights():
    observations = (
        make_observation(transaction_id="ZERO-1", quality_score=0.0),
        make_observation(transaction_id="ZERO-2", liquidity_score=0.0),
    )

    result = weight_comparables(make_bond(), observations)

    assert result.effective_sample_size == 0.0
    assert all(item.normalized_weight == 0.0 for item in result.comparables)


def test_empty_observations_return_empty_result():
    result = weight_comparables(make_bond(), ())

    assert result.comparables == ()
    assert result.total_observations == 0
    assert result.effective_sample_size == 0.0


def test_invalid_weighting_configuration_is_rejected():
    with pytest.raises(ValueError):
        WeightingConfig(recency_half_life_days=0)


def test_same_issuer_receives_small_similarity_bonus():
    target = make_bond()

    same_issuer = make_observation(
        transaction_id="SAME",
        issuer="Target Finance",
    )
    other_issuer = make_observation(
        transaction_id="OTHER",
        issuer="Different Finance",
    )

    result = weight_comparables(target, (same_issuer, other_issuer))
    weights = {item.transaction_id: item for item in result.comparables}

    assert weights["SAME"].similarity > weights["OTHER"].similarity
