from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from valora.core.models import ValuationResult


class ValuationOutcome(BaseModel):
    """Complete engine response, including explicit abstention."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["VALUED", "LOW_EVIDENCE", "ABSTAINED"]
    valuation: ValuationResult | None = None
    reliability_score: float = Field(ge=0, le=1, allow_inf_nan=False)
    reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_outcome(self):
        if self.status == "ABSTAINED":
            if self.valuation is not None:
                raise ValueError("An abstained outcome cannot contain a valuation")
        else:
            if self.valuation is None:
                raise ValueError("A non-abstained outcome must contain a valuation")
            if self.valuation.status != self.status:
                raise ValueError("Outcome and valuation statuses must match")
        return self
