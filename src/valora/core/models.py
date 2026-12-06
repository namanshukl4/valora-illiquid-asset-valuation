from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


FinitePositive = Field(gt=0, allow_inf_nan=False)
FiniteRate = Field(ge=0.0, le=1.0, allow_inf_nan=False)
FiniteYield = Field(gt=-0.99, lt=5.0, allow_inf_nan=False)


def _reject_bool(value):
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid numeric inputs")
    return value


class Bond(BaseModel):
    """A fixed-rate bullet bond with annual coupon payments."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    security_id: str = Field(min_length=1)
    issuer: str = Field(min_length=1)
    sector: str = Field(min_length=1)
    rating: str = Field(min_length=1)

    face_value: float = Field(default=1000.0, gt=0, allow_inf_nan=False)
    coupon_rate: float = FiniteRate
    maturity_years: int = Field(gt=0)

    @field_validator("face_value", "coupon_rate", "maturity_years", mode="before")
    @classmethod
    def reject_bool_numbers(cls, value):
        return _reject_bool(value)

    @field_validator("security_id", "issuer", "sector", "rating")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Text fields cannot contain only whitespace")
        return value


class TradeObservation(BaseModel):
    """Observed market transaction for a comparable security."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transaction_id: str = Field(min_length=1)
    security_id: str = Field(min_length=1)
    issuer: str = Field(min_length=1)
    sector: str = Field(min_length=1)
    rating: str = Field(min_length=1)

    face_value: float = Field(default=1000.0, gt=0, allow_inf_nan=False)
    coupon_rate: float = FiniteRate
    maturity_years: int = Field(gt=0)

    annual_yield: float = FiniteYield
    age_days: int = Field(ge=0)

    liquidity_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    quality_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator(
        "face_value",
        "coupon_rate",
        "maturity_years",
        "annual_yield",
        "age_days",
        "liquidity_score",
        "quality_score",
        mode="before",
    )
    @classmethod
    def reject_bool_numbers(cls, value):
        return _reject_bool(value)

    @field_validator("transaction_id", "security_id", "issuer", "sector", "rating")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Text fields cannot contain only whitespace")
        return value


class ValuationRequest(BaseModel):
    """Input required to value one bond against market observations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bond: Bond
    benchmark_yield: float = FiniteYield
    observations: tuple[TradeObservation, ...] = Field(min_length=1)

    @field_validator("benchmark_yield", mode="before")
    @classmethod
    def reject_bool_benchmark(cls, value):
        return _reject_bool(value)

    @model_validator(mode="after")
    def transaction_ids_must_be_unique(self):
        ids = [observation.transaction_id for observation in self.observations]
        if len(ids) != len(set(ids)):
            raise ValueError("Transaction IDs must be unique within a valuation request")
        return self


class ValuationResult(BaseModel):
    """Explainable valuation output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    security_id: str
    estimated_yield: float = Field(allow_inf_nan=False)
    benchmark_yield: float = Field(allow_inf_nan=False)
    estimated_spread: float = Field(allow_inf_nan=False)

    fair_value: float = Field(gt=0, allow_inf_nan=False)
    lower_bound: float = Field(gt=0, allow_inf_nan=False)
    upper_bound: float = Field(gt=0, allow_inf_nan=False)

    comparable_count: int = Field(ge=0)
    effective_comparable_count: float = Field(ge=0, allow_inf_nan=False)

    reliability_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    status: Literal["VALUED", "LOW_EVIDENCE", "ABSTAINED"]

    explanation: tuple[str, ...] = ()

    @field_validator(
        "estimated_yield",
        "benchmark_yield",
        "estimated_spread",
        "fair_value",
        "lower_bound",
        "upper_bound",
        "comparable_count",
        "effective_comparable_count",
        "reliability_score",
        mode="before",
    )
    @classmethod
    def reject_bool_numbers(cls, value):
        return _reject_bool(value)

    @model_validator(mode="after")
    def validate_result_consistency(self):
        if not self.lower_bound <= self.fair_value <= self.upper_bound:
            raise ValueError("Valuation interval must contain the fair value")

        if self.effective_comparable_count > self.comparable_count:
            raise ValueError("Effective comparable count cannot exceed total count")

        expected_spread = self.estimated_yield - self.benchmark_yield
        if abs(self.estimated_spread - expected_spread) > 1e-9:
            raise ValueError("Estimated spread must equal estimated yield minus benchmark yield")

        return self
