"""Deterministic synthetic observations for the VALORA demonstration.

These records are illustrative only and are not real market transactions.
"""

from valora.core.models import Bond, TradeObservation, ValuationRequest


def build_demo_request() -> ValuationRequest:
    """Build a self-contained valuation request with synthetic observations."""

    target = Bond(
        security_id="DEMO-INFRA-001",
        issuer="Example Infrastructure Ltd",
        sector="Infrastructure",
        rating="AA",
        face_value=1000.0,
        coupon_rate=0.08,
        maturity_years=5,
    )

    observations = (
        TradeObservation(
            transaction_id="SYN-001",
            security_id="COMP-INFRA-001",
            issuer="Example Infrastructure Ltd",
            sector="Infrastructure",
            rating="AA",
            face_value=1000.0,
            coupon_rate=0.08,
            maturity_years=5,
            annual_yield=0.087,
            age_days=15,
            liquidity_score=0.95,
            quality_score=0.98,
        ),
        TradeObservation(
            transaction_id="SYN-002",
            security_id="COMP-INFRA-002",
            issuer="North Infrastructure Ltd",
            sector="Infrastructure",
            rating="AA",
            face_value=1000.0,
            coupon_rate=0.082,
            maturity_years=5,
            annual_yield=0.089,
            age_days=30,
            liquidity_score=0.90,
            quality_score=0.95,
        ),
        TradeObservation(
            transaction_id="SYN-003",
            security_id="COMP-INFRA-003",
            issuer="Western Infrastructure Ltd",
            sector="Infrastructure",
            rating="AA",
            face_value=1000.0,
            coupon_rate=0.078,
            maturity_years=6,
            annual_yield=0.091,
            age_days=45,
            liquidity_score=0.85,
            quality_score=0.92,
        ),
        TradeObservation(
            transaction_id="SYN-004",
            security_id="COMP-INFRA-004",
            issuer="Central Infrastructure Ltd",
            sector="Infrastructure",
            rating="AA",
            face_value=1000.0,
            coupon_rate=0.08,
            maturity_years=5,
            annual_yield=0.090,
            age_days=60,
            liquidity_score=0.88,
            quality_score=0.94,
        ),
        TradeObservation(
            transaction_id="SYN-005",
            security_id="COMP-INFRA-005",
            issuer="Eastern Infrastructure Ltd",
            sector="Infrastructure",
            rating="AA",
            face_value=1000.0,
            coupon_rate=0.081,
            maturity_years=4,
            annual_yield=0.088,
            age_days=75,
            liquidity_score=0.82,
            quality_score=0.90,
        ),
    )

    return ValuationRequest(
        bond=target,
        benchmark_yield=0.065,
        observations=observations,
    )
