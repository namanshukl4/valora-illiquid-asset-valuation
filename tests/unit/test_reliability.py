import pytest

from valora.comparables.weighting import weight_comparables
from valora.core.models import Bond, TradeObservation
from valora.reliability.diagnostics import (
    ReliabilityConfig,
    assess_reliability,
)


def make_bond():
    return Bond(
        security_id="TARGET",
        issuer="Target Issuer",
        sector="Infrastructure",
        rating="AA",
        coupon_rate=0.08,
        maturity_years=5,
    )


def make_observation(
    transaction_id,
    *,
    age_days=30,
    annual_yield=0.09,
    quality_score=1.0,
    liquidity_score=1.0,
):
    return TradeObservation(
        transaction_id=transaction_id,
        security_id=f"SEC-{transaction_id}",
        issuer="Target Issuer",
        sector="Infrastructure",
        rating="AA",
        coupon_rate=0.08,
        maturity_years=5,
        annual_yield=annual_yield,
        age_days=age_days,
        liquidity_score=liquidity_score,
        quality_score=quality_score,
    )


def assess(observations, config=None):
    weighting = weight_comparables(make_bond(), tuple(observations))
    return assess_reliability(tuple(observations), weighting, config)


def test_three_fresh_comparables_can_be_valued():
    observations = [
        make_observation("T1"),
        make_observation("T2"),
        make_observation("T3"),
    ]

    result = assess(observations)

    assert result.status == "VALUED"
    assert result.usable_comparable_count == 3
    assert result.effective_sample_size == pytest.approx(3.0)
    assert 0 <= result.reliability_score <= 1


def test_no_positive_weight_evidence_abstains():
    observations = [
        make_observation("T1", quality_score=0, liquidity_score=0),
    ]

    result = assess(observations)

    assert result.status == "ABSTAINED"
    assert result.reliability_score == 0
    assert result.usable_comparable_count == 0


def test_insufficient_comparables_returns_low_evidence():
    observations = [
        make_observation("T1"),
        make_observation("T2"),
    ]

    result = assess(observations)

    assert result.status == "LOW_EVIDENCE"
    assert result.usable_comparable_count == 2


def test_stale_observations_are_not_counted_as_fresh():
    observations = [
        make_observation("T1", age_days=500),
        make_observation("T2", age_days=600),
        make_observation("T3", age_days=700),
    ]

    result = assess(observations)

    assert result.status == "ABSTAINED"
    assert result.usable_comparable_count == 0
    assert result.maximum_observation_age_days == 700


def test_mixed_stale_and_fresh_observations_use_fresh_evidence():
    observations = [
        make_observation("T1", age_days=30),
        make_observation("T2", age_days=60),
        make_observation("T3", age_days=500),
    ]

    result = assess(observations)

    assert result.usable_comparable_count == 2
    assert result.status == "LOW_EVIDENCE"


def test_dominant_comparable_triggers_low_evidence():
    observations = [
        make_observation("T1", quality_score=1.0, liquidity_score=1.0),
        make_observation("T2", quality_score=0.01, liquidity_score=0.01),
        make_observation("T3", quality_score=0.01, liquidity_score=0.01),
    ]

    result = assess(observations)

    assert result.status == "LOW_EVIDENCE"
    assert result.maximum_weight_share > 0.75


def test_outlier_is_flagged_without_removing_observation():
    observations = [
        make_observation("T1", annual_yield=0.09),
        make_observation("T2", annual_yield=0.091),
        make_observation("T3", annual_yield=0.089),
        make_observation("T4", annual_yield=0.20),
        make_observation("T5", annual_yield=0.092),
    ]

    result = assess(observations)

    assert "T4" in result.outlier_transaction_ids
    assert result.usable_comparable_count == 5


def test_reliability_score_is_bounded():
    observations = [
        make_observation("T1"),
        make_observation("T2"),
        make_observation("T3"),
        make_observation("T4"),
    ]

    result = assess(observations)

    assert 0 <= result.reliability_score <= 1


def test_duplicate_observation_ids_are_rejected():
    observations = [
        make_observation("T1"),
        make_observation("T1"),
    ]

    weighting = weight_comparables(make_bond(), tuple(observations))

    with pytest.raises(ValueError, match="unique"):
        assess_reliability(tuple(observations), weighting)


def test_invalid_reliability_configuration_is_rejected():
    with pytest.raises(ValueError):
        ReliabilityConfig(min_comparables=0)

    with pytest.raises(ValueError):
        ReliabilityConfig(max_weight_share=0)

    with pytest.raises(ValueError):
        ReliabilityConfig(max_observation_age_days=-1)
