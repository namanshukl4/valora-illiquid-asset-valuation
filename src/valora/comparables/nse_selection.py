"""Auditable comparable selection for NSE ISIN-level bond observations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import exp, isfinite

from valora.data.nse_csv import NSEBondRecord, NSESnapshot, is_valid_isin


@dataclass(frozen=True)
class NSESelectionConfig:
    """Hard eligibility limits and similarity scales."""

    max_maturity_gap_days: int = 730
    max_coupon_gap_pct: float = 2.0
    maturity_scale_days: float = 365.0
    coupon_scale_pct: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_maturity_gap_days, bool)
            or not isinstance(self.max_maturity_gap_days, int)
            or self.max_maturity_gap_days <= 0
        ):
            raise ValueError("max_maturity_gap_days must be a positive integer")
        for name in ("max_coupon_gap_pct", "maturity_scale_days", "coupon_scale_pct"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class NSEComparable:
    """One eligible security and its transparent similarity diagnostics."""

    record: NSEBondRecord
    similarity_score: float
    maturity_gap_days: int
    coupon_gap_pct: float


@dataclass(frozen=True)
class NSERejection:
    """One excluded security and the reason it was not selected."""

    isin: str
    reason: str


@dataclass(frozen=True)
class NSEComparableSelection:
    """Auditable result of selecting same-issuer NSE comparables."""

    target: NSEBondRecord
    issuer_key: str
    selected: tuple[NSEComparable, ...]
    rejected: tuple[NSERejection, ...]
    snapshot_date: date
    snapshot_sha256: str


def select_nse_comparables(
    snapshot: NSESnapshot,
    target_isin: str,
    issuer_key_by_isin: dict[str, str],
    config: NSESelectionConfig | None = None,
) -> NSEComparableSelection:
    """Select same-issuer securities using explicit issuer keys.

    The target ISIN is always excluded. Missing issuer identity or missing
    coupon, maturity, or weighted-average yield is never inferred.
    NSE trade counts are retained in source records but do not affect scores.
    """
    config = config or NSESelectionConfig()
    if not isinstance(target_isin, str) or not is_valid_isin(target_isin):
        raise ValueError(f"Invalid target ISIN format: {target_isin!r}")
    target_isin = target_isin.strip().upper()

    records_by_isin = {record.isin: record for record in snapshot.records}
    if target_isin not in records_by_isin:
        raise ValueError(f"Target ISIN not found in NSE snapshot: {target_isin}")

    normalized_keys: dict[str, str] = {}
    for isin, key in issuer_key_by_isin.items():
        if not isinstance(isin, str) or not isin.strip():
            raise ValueError("Issuer mapping keys must be non-empty ISIN strings")
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Issuer key must be non-empty for ISIN: {isin}")
        norm_isin = isin.strip().upper()
        norm_key = key.strip().casefold()
        if norm_isin in normalized_keys and normalized_keys[norm_isin] != norm_key:
            raise ValueError(f"Conflicting issuer keys for normalized ISIN: {norm_isin}")
        normalized_keys[norm_isin] = norm_key

    unknown_keys = set(normalized_keys) - set(records_by_isin)
    if unknown_keys:
        raise ValueError(f"Issuer keys contain unknown ISINs: {sorted(unknown_keys)}")

    target_key = normalized_keys.get(target_isin)
    if target_key is None:
        raise ValueError(f"An explicit issuer key is required for target ISIN: {target_isin}")

    target = records_by_isin[target_isin]
    if (
        target.parsed_coupon_pct is None
        or target.parsed_maturity_date is None
        or target.weighted_average_yield_pct is None
    ):
        raise ValueError("Target requires parsed coupon, maturity, and weighted-average yield")

    selected: list[NSEComparable] = []
    rejected: list[NSERejection] = []

    for record in snapshot.records:
        if record.isin == target_isin:
            continue

        candidate_key = normalized_keys.get(record.isin)
        if candidate_key is None:
            rejected.append(NSERejection(record.isin, "issuer key not supplied"))
            continue
        if candidate_key != target_key:
            rejected.append(NSERejection(record.isin, "issuer key mismatch"))
            continue

        if (
            record.parsed_coupon_pct is None
            or record.parsed_maturity_date is None
            or record.weighted_average_yield_pct is None
        ):
            rejected.append(
                NSERejection(record.isin, "coupon, maturity, or weighted-average yield missing")
            )
            continue

        maturity_gap = abs(
            (record.parsed_maturity_date - target.parsed_maturity_date).days
        )
        coupon_gap = abs(record.parsed_coupon_pct - target.parsed_coupon_pct)

        if maturity_gap > config.max_maturity_gap_days:
            rejected.append(NSERejection(record.isin, "maturity gap exceeds configured limit"))
            continue
        if coupon_gap > config.max_coupon_gap_pct:
            rejected.append(NSERejection(record.isin, "coupon gap exceeds configured limit"))
            continue

        maturity_component = maturity_gap / config.maturity_scale_days
        coupon_component = coupon_gap / config.coupon_scale_pct
        score = exp(-0.5 * (maturity_component**2 + coupon_component**2))

        selected.append(
            NSEComparable(
                record=record,
                similarity_score=score,
                maturity_gap_days=maturity_gap,
                coupon_gap_pct=coupon_gap,
            )
        )

    selected.sort(key=lambda item: (-item.similarity_score, item.record.isin))
    rejected.sort(key=lambda item: item.isin)

    return NSEComparableSelection(
        target=target,
        issuer_key=target_key,
        selected=tuple(selected),
        rejected=tuple(rejected),
        snapshot_date=snapshot.retrieved_on,
        snapshot_sha256=snapshot.sha256,
    )
