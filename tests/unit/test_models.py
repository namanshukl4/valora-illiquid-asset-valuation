import pytest
from pydantic import ValidationError

from valora.core.models import (
    Bond,
    TradeObservation,
    ValuationRequest,
    ValuationResult,
)


def make_bond(**overrides):
    data = {
        "security_id": "BOND-001",
        "issuer": "Example Finance Ltd",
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
        "security_id": "BOND-002",
        "issuer": "Another Finance Ltd",
        "sector": "Financial Services",
        "rating": "AA",
        "face_value": 1000.0,
        "coupon_rate": 0.075,
        "maturity_years": 5,
        "annual_yield": 0.09,
        "age_days": 10,
        "liquidity_score": 0.8,
        "quality_score": 0.95,
    }
    data.update(overrides)
    return TradeObservation(**data)


def make_result(**overrides):
    data = {
        "security_id": "BOND-001",
        "estimated_yield": 0.09,
        "benchmark_yield": 0.065,
        "estimated_spread": 0.025,
        "fair_value": 950.0,
        "lower_bound": 900.0,
        "upper_bound": 1000.0,
        "comparable_count": 5,
        "effective_comparable_count": 3.2,
        "reliability_score": 0.8,
        "status": "VALUED",
        "explanation": ("Five comparable trades were considered.",),
    }
    data.update(overrides)
    return ValuationResult(**data)


def test_valid_bond():
    assert make_bond().security_id == "BOND-001"


def test_text_fields_are_stripped():
    bond = make_bond(issuer="  Example Finance Ltd  ")
    assert bond.issuer == "Example Finance Ltd"


def test_rejects_negative_face_value():
    with pytest.raises(ValidationError):
        make_bond(face_value=-1000)


def test_rejects_coupon_above_one():
    with pytest.raises(ValidationError):
        make_bond(coupon_rate=1.5)


def test_rejects_non_finite_face_value():
    with pytest.raises(ValidationError):
        make_bond(face_value=float("inf"))


def test_rejects_zero_maturity():
    with pytest.raises(ValidationError):
        make_bond(maturity_years=0)


def test_rejects_whitespace_issuer():
    with pytest.raises(ValidationError):
        make_bond(issuer="   ")


def test_valid_observation():
    assert make_observation().annual_yield == 0.09


def test_rejects_invalid_liquidity():
    with pytest.raises(ValidationError):
        make_observation(liquidity_score=1.5)


def test_rejects_negative_transaction_age():
    with pytest.raises(ValidationError):
        make_observation(age_days=-1)


def test_request_requires_market_evidence():
    with pytest.raises(ValidationError):
        ValuationRequest(
            bond=make_bond(),
            benchmark_yield=0.065,
            observations=(),
        )


def test_request_rejects_duplicate_transaction_ids():
    first = make_observation(transaction_id="TX-001")
    second = make_observation(transaction_id="TX-001", security_id="BOND-003")

    with pytest.raises(ValidationError):
        ValuationRequest(
            bond=make_bond(),
            benchmark_yield=0.065,
            observations=(first, second),
        )


def test_bond_is_immutable():
    bond = make_bond()

    with pytest.raises(ValidationError):
        bond.face_value = 2000.0


def test_valid_valuation_result():
    result = make_result()
    assert result.estimated_spread == pytest.approx(0.025)


def test_result_interval_must_contain_fair_value():
    with pytest.raises(ValidationError):
        make_result(lower_bound=960.0)


def test_result_spread_must_be_consistent():
    with pytest.raises(ValidationError):
        make_result(estimated_spread=0.05)


def test_effective_comparables_cannot_exceed_total():
    with pytest.raises(ValidationError):
        make_result(
            comparable_count=2,
            effective_comparable_count=3.0,
        )
