from dataclasses import dataclass

from valora.core.models import Bond


@dataclass(frozen=True)
class CashFlow:
    """A bond cash flow occurring at an integer annual period."""

    period: int
    amount: float


def generate_cashflows(bond: Bond) -> tuple[CashFlow, ...]:
    """Generate annual coupon payments and final principal repayment."""
    annual_coupon = bond.face_value * bond.coupon_rate
    cashflows = []

    for period in range(1, bond.maturity_years + 1):
        amount = annual_coupon
        if period == bond.maturity_years:
            amount += bond.face_value
        cashflows.append(CashFlow(period=period, amount=amount))

    return tuple(cashflows)
