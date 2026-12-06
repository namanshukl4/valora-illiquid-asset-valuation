import pytest

from valora.core.models import Bond
from valora.pricing.cashflows import CashFlow, generate_cashflows
from valora.pricing.discounting import discount_cashflows, price_bond


def make_bond(**overrides):
    data = {
        "security_id": "BOND-PRICE-001",
        "issuer": "Example Finance",
        "sector": "Financial Services",
        "rating": "AA",
        "face_value": 1000.0,
        "coupon_rate": 0.10,
        "maturity_years": 3,
    }
    data.update(overrides)
    return Bond(**data)


def test_generates_one_cashflow_per_year():
    cashflows = generate_cashflows(make_bond())
    assert len(cashflows) == 3
    assert [item.period for item in cashflows] == [1, 2, 3]


def test_coupon_and_principal_cashflows_are_correct():
    cashflows = generate_cashflows(make_bond())
    assert [item.amount for item in cashflows] == pytest.approx(
        [100.0, 100.0, 1100.0]
    )


def test_par_bond_is_valued_at_face_when_coupon_equals_yield():
    assert price_bond(make_bond(), 0.10) == pytest.approx(1000.0)


def test_zero_yield_price_equals_sum_of_cashflows():
    assert price_bond(make_bond(), 0.0) == pytest.approx(1300.0)


def test_price_decreases_when_yield_increases():
    bond = make_bond()
    assert price_bond(bond, 0.05) > price_bond(bond, 0.15)


def test_price_is_positive_for_valid_yield():
    assert price_bond(make_bond(), 0.25) > 0


def test_discounting_rejects_yield_equal_to_negative_one():
    with pytest.raises(ValueError):
        discount_cashflows(generate_cashflows(make_bond()), -1.0)


def test_discounting_rejects_non_finite_yield():
    with pytest.raises(ValueError):
        discount_cashflows(generate_cashflows(make_bond()), float("nan"))


def test_discounting_rejects_negative_period():
    with pytest.raises(ValueError):
        discount_cashflows((CashFlow(period=-1, amount=100.0),), 0.05)


def test_zero_coupon_bond_price_is_discounted_principal():
    bond = make_bond(coupon_rate=0.0, maturity_years=2)
    assert price_bond(bond, 0.05) == pytest.approx(1000.0 / (1.05**2))


def test_discounting_rejects_negative_cashflow_amount():
    with pytest.raises(ValueError):
        discount_cashflows((CashFlow(period=1, amount=-100.0),), 0.05)


def test_longer_maturity_changes_price_for_discounted_bond():
    short_bond = make_bond(maturity_years=2)
    long_bond = make_bond(maturity_years=5)
    assert price_bond(long_bond, 0.15) < price_bond(short_bond, 0.15)
