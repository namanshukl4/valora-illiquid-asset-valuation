"""Comparable-based yield cross-check for NSE aggregate bond observations."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from valora.comparables.nse_selection import NSEComparableSelection


@dataclass(frozen=True)
class NSEYieldEstimate:
    """Transparent yield estimate and evidence diagnostics."""

    target_isin: str
    observed_target_yield_pct: float
    comparable_yield_pct: float | None
    comparable_yield_min_pct: float | None
    comparable_yield_max_pct: float | None
    difference_from_target_bps: float | None
    comparable_count: int
    effective_sample_size: float
    status: str
    snapshot_sha256: str


def estimate_nse_comparable_yield(
    selection: NSEComparableSelection,
    minimum_comparables: int = 3,
) -> NSEYieldEstimate:
    """Estimate yield from similarity-weighted comparable securities.

    Similarity scores are used as weights. NSE trade counts are not treated
    as independent observations. The output range is the observed comparable
    yield range, not a confidence or prediction interval.

    If no eligible comparables exist, the function abstains and returns
    NO_EVIDENCE rather than inventing a yield estimate.
    """
    if (
        isinstance(minimum_comparables, bool)
        or not isinstance(minimum_comparables, int)
        or minimum_comparables < 1
    ):
        raise ValueError("minimum_comparables must be a positive integer")

    target_yield = selection.target.weighted_average_yield_pct
    if target_yield is None or not isfinite(target_yield):
        raise ValueError("Target weighted-average yield is required")

    if not selection.selected:
        return NSEYieldEstimate(
            target_isin=selection.target.isin,
            observed_target_yield_pct=float(target_yield),
            comparable_yield_pct=None,
            comparable_yield_min_pct=None,
            comparable_yield_max_pct=None,
            difference_from_target_bps=None,
            comparable_count=0,
            effective_sample_size=0.0,
            status="NO_EVIDENCE",
            snapshot_sha256=selection.snapshot_sha256,
        )

    weights = [item.similarity_score for item in selection.selected]
    yields = [
        item.record.weighted_average_yield_pct
        for item in selection.selected
    ]

    if any(
        not isfinite(weight) or weight <= 0
        for weight in weights
    ):
        raise ValueError("Comparable similarity weights must be finite and positive")

    if any(
        value is None or not isfinite(value)
        for value in yields
    ):
        raise ValueError("Every selected comparable must have a valid yield")

    total_weight = sum(weights)
    comparable_yield = sum(
        weight * value
        for weight, value in zip(weights, yields)
    ) / total_weight

    effective_sample_size = total_weight**2 / sum(
        weight**2 for weight in weights
    )

    yield_values = [float(value) for value in yields]

    return NSEYieldEstimate(
        target_isin=selection.target.isin,
        observed_target_yield_pct=float(target_yield),
        comparable_yield_pct=comparable_yield,
        comparable_yield_min_pct=min(yield_values),
        comparable_yield_max_pct=max(yield_values),
        difference_from_target_bps=(
            comparable_yield - float(target_yield)
        ) * 100,
        comparable_count=len(selection.selected),
        effective_sample_size=effective_sample_size,
        status=(
            "SUFFICIENT_COMPARABLES"
            if len(selection.selected) >= minimum_comparables
            else "LOW_EVIDENCE"
        ),
        snapshot_sha256=selection.snapshot_sha256,
    )
