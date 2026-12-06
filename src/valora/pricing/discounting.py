import math

from valora.core.models import Bond
from valora.pricing.cashflows import generate_cashflows


def discount_cashflows(cashflows, annual_yield: float) -> float:
    """Discount annual cash flows using a single annual effective yield."""
    if not math.isfinite(annual_yield) or annual_yield <= -1.0:
        raise ValueError("annual_yield must be finite and greater than -1")

    present_value = 0.0

    for cashflow in cashflows:
        if cashflow.period <= 0:
            raise ValueError("Cash-flow periods must be positive")
        if not math.isfinite(cashflow.amount) or cashflow.amount < 0:
            raise ValueError("Cash-flow amounts must be finite and non-negative")

        present_value += cashflow.amount / (
            (1.0 + annual_yield) ** cashflow.period
        )

    return present_value


def price_bond(bond: Bond, annual_yield: float) -> float:
    """Calculate the present value of a fixed-rate annual-pay bullet bond."""
    return discount_cashflows(generate_cashflows(bond), annual_yield)
