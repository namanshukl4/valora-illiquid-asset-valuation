import pytest

from valora.core.models import Bond, TradeObservation, ValuationRequest
from valora.core.outcomes import ValuationOutcome
from valora.pricing.engine import (
    ValuationEngineConfig,
    value_bond,
)


def make_bond():
    return Bond(
        security_id="TARGET-001",
        issuer="Target Infrastructure Ltd",
        sector="Infrastructure",
        rating="AA",
        face_value=1000,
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
        issuer="Target Infrastructure Ltd",
        sector="Infrastructure",
        rating="AA",
        face_value=1000,
        coupon_rate=0.08,
        maturity_years=5,
        annual_yield=annual_yield,
        age_days=age_days,
        quality_score=quality_score,
        liquidity_score=liquidity_score,
    )


def make_request(observations):
    return ValuationRequest(
        bond=make_bond(),
        benchmark_yield=0.065,
        observations=tuple(observations),
    )


def test_end_to_end_valuation_produces_fair_value():
    observations = [
        make_observation("T1", annual_yield=0.088),
        make_observation("T2", annual_yield=0.090),
        make_observation("T3", annual_yield=0.092),
        make_observation("T4", annual_yield=0.091),
    ]

    outcome = value_bond(make_request(observations))

    assert isinstance(outcome, ValuationOutcome)
    assert outcome.status == "VALUED"
    assert outcome.valuation is not None

    valuation = outcome.valuation

    assert valuation.security_id == "TARGET-001"
    assert valuation.fair_value > 0
    assert valuation.lower_bound <= valuation.fair_value
    assert valuation.fair_value <= valuation.upper_bound
    assert valuation.estimated_spread == pytest.approx(
        valuation.estimated_yield - 0.065
    )


def test_price_interval_is_inversely_related_to_yield_interval():
    observations = [
        make_observation("T1", annual_yield=0.075),
        make_observation("T2", annual_yield=0.095),
        make_observation("T3", annual_yield=0.085),
        make_observation("T4", annual_yield=0.105),
    ]

    outcome = value_bond(make_request(observations))

    assert outcome.valuation is not None

    valuation = outcome.valuation

    assert valuation.lower_bound < valuation.upper_bound


def test_stale_observations_are_excluded_before_estimation():
    observations = [
        make_observation("T1", age_days=30, annual_yield=0.09),
        make_observation("T2", age_days=60, annual_yield=0.091),
        make_observation("T3", age_days=500, annual_yield=0.40),
        make_observation("T4", age_days=600, annual_yield=0.50),
    ]

    outcome = value_bond(make_request(observations))

    assert outcome.valuation is not None
    assert outcome.valuation.comparable_count == 2
    assert outcome.status == "LOW_EVIDENCE"
    assert outcome.valuation.estimated_yield < 0.10


def test_no_usable_evidence_abstains_without_fabricated_price():
    observations = [
        make_observation(
            "T1",
            quality_score=0,
            liquidity_score=0,
        ),
        make_observation(
            "T2",
            quality_score=0,
            liquidity_score=0,
        ),
    ]

    outcome = value_bond(make_request(observations))

    assert outcome.status == "ABSTAINED"
    assert outcome.valuation is None
    assert outcome.reliability_score == 0


def test_all_stale_observations_cause_abstention():
    observations = [
        make_observation("T1", age_days=500),
        make_observation("T2", age_days=600),
        make_observation("T3", age_days=700),
    ]

    outcome = value_bond(make_request(observations))

    assert outcome.status == "ABSTAINED"
    assert outcome.valuation is None


def test_low_evidence_still_returns_valuation_with_warning():
    observations = [
        make_observation("T1", annual_yield=0.09),
        make_observation("T2", annual_yield=0.091),
    ]

    outcome = value_bond(make_request(observations))

    assert outcome.status == "LOW_EVIDENCE"
    assert outcome.valuation is not None
    assert outcome.valuation.fair_value > 0
    assert outcome.reasons


def test_valuation_is_deterministic():
    observations = [
        make_observation("T1", annual_yield=0.088),
        make_observation("T2", annual_yield=0.090),
        make_observation("T3", annual_yield=0.092),
        make_observation("T4", annual_yield=0.091),
    ]

    request = make_request(observations)

    first = value_bond(request)
    second = value_bond(request)

    assert first == second


def test_outcome_rejects_valuation_when_abstained():
    from valora.core.models import ValuationResult

    fake_valuation = ValuationResult(
        security_id="TARGET-001",
        estimated_yield=0.09,
        benchmark_yield=0.065,
        estimated_spread=0.025,
        fair_value=950,
        lower_bound=900,
        upper_bound=1000,
        comparable_count=0,
        effective_comparable_count=0,
        reliability_score=0,
        status="ABSTAINED",
    )

    with pytest.raises(ValueError, match="cannot contain a valuation"):
        ValuationOutcome(
            status="ABSTAINED",
            valuation=fake_valuation,
            reliability_score=0,
        )
