"""VALORA CLI backed by a reproducible NSE corporate-bond snapshot."""

import json
from pathlib import Path

from valora.comparables.nse_selection import select_nse_comparables
from valora.data.nse_csv import NSE_SOURCE_URL, load_nse_snapshot
from valora.inference.nse_yield import estimate_nse_comparable_yield


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "nse_corporate_bond_trades.csv"
)

TARGET_ISIN = "INE556F08LA4"

# Explicitly mapped issuer identities; no issuer is inferred from an ISIN prefix.
ISSUER_KEY_BY_ISIN = {
    "INE556F08LA4": "small industries development bank of india",
    "INE556F08LG1": "small industries development bank of india",
    "INE556F08KR0": "small industries development bank of india",
}


def build_nse_report(data_path: str | Path | None = None) -> dict:
    """Build an auditable comparable-yield report from the NSE snapshot."""

    source_path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    snapshot = load_nse_snapshot(source_path)

    selection = select_nse_comparables(
        snapshot=snapshot,
        target_isin=TARGET_ISIN,
        issuer_key_by_isin=ISSUER_KEY_BY_ISIN,
    )
    estimate = estimate_nse_comparable_yield(selection)

    target = selection.target

    return {
        "data_source": {
            "name": "NSE Corporate Bonds Traded on Exchange",
            "url": NSE_SOURCE_URL,
            "retrieved_on": snapshot.retrieved_on.isoformat(),
            "source_path": str(source_path),
            "record_count": len(snapshot.records),
            "sha256": snapshot.sha256,
            "observation_unit": "ISIN-level aggregate security observation",
            "update_frequency_note": (
                "NSE reporting is not a real-time transaction feed."
            ),
        },
        "methodology": {
            "selection": (
                "Explicit same-issuer mapping with maturity and coupon eligibility "
                "limits, followed by Gaussian similarity weighting."
            ),
            "weighting": (
                "Similarity scores determine comparable weights. Reported trade "
                "counts are metadata and are not treated as independent samples."
            ),
        },
        "target": {
            "isin": target.isin,
            "descriptor": target.descriptor,
            "coupon_pct": target.parsed_coupon_pct,
            "maturity_date": (
                target.parsed_maturity_date.isoformat()
                if target.parsed_maturity_date else None
            ),
            "observed_weighted_average_price": target.weighted_average_price,
            "observed_weighted_average_yield_pct": (
                target.weighted_average_yield_pct
            ),
            "reported_trade_count": target.trade_count,
            "reported_value_crore": target.value_crore,
        },
        "comparable_estimate": {
            "target_observed_yield_pct": estimate.observed_target_yield_pct,
            "similarity_weighted_comparable_yield_pct": (
                estimate.comparable_yield_pct
            ),
            "comparable_yield_min_pct": estimate.comparable_yield_min_pct,
            "comparable_yield_max_pct": estimate.comparable_yield_max_pct,
            "difference_from_target_bps": (
                estimate.difference_from_target_bps
            ),
            "comparable_security_count": estimate.comparable_count,
            "effective_sample_size": estimate.effective_sample_size,
            "status": estimate.status,
            "interval": None,
            "interval_note": (
                "Not estimated: the observed yield range is not a confidence "
                "interval because the inputs are aggregate security-level rows, "
                "not independent transaction-level observations."
            ),
            "snapshot_sha256": estimate.snapshot_sha256,
        },
        "selected_comparables": [
            {
                "isin": item.record.isin,
                "descriptor": item.record.descriptor,
                "coupon_pct": item.record.parsed_coupon_pct,
                "maturity_date": (
                    item.record.parsed_maturity_date.isoformat()
                    if item.record.parsed_maturity_date else None
                ),
                "weighted_average_price": (
                    item.record.weighted_average_price
                ),
                "weighted_average_yield_pct": (
                    item.record.weighted_average_yield_pct
                ),
                "reported_trade_count": item.record.trade_count,
                "reported_value_crore": item.record.value_crore,
                "similarity_score": item.similarity_score,
                "maturity_gap_days": item.maturity_gap_days,
                "coupon_gap_pct": item.coupon_gap_pct,
            }
            for item in selection.selected
        ],
        "rejected_security_count": len(selection.rejected),
        "rejections": [
            {"isin": item.isin, "reason": item.reason}
            for item in selection.rejected
        ],
        "limitations": [
            "The source contains aggregate security-level rows, not individual trades.",
            "Reported trade counts do not establish independent observations.",
            "Issuer mapping is explicit and limited to the supplied ISIN mapping.",
            "The source does not provide all bond cash-flow conventions or credit fields.",
            "No confidence interval, benchmark spread, or fair value is inferred.",
            "The comparable yield is a cross-check, not a calibrated fair-value claim.",
        ],
    }


def main() -> None:
    """Run the NSE-backed comparable-yield demonstration."""

    report = build_nse_report()

    print("=" * 72)
    print("VALORA — Probabilistic Valuation & Uncertainty Intelligence Engine")
    print("=" * 72)
    print("DATA: NSE CORPORATE BOND MARKET SNAPSHOT")
    print()
    print("Target ISIN:", report["target"]["isin"])
    print(
        "Observed target WAP:",
        report["target"]["observed_weighted_average_price"],
    )
    print(
        "Observed target YTM:",
        f'{report["target"]["observed_weighted_average_yield_pct"]:.4f}%',
    )
    print(
        "Similarity-weighted comparable YTM:",
        f'{report["comparable_estimate"]["similarity_weighted_comparable_yield_pct"]:.4f}%',
    )
    print(
        "Difference from target:",
        f'{report["comparable_estimate"]["difference_from_target_bps"]:.2f} bps',
    )
    print(
        "Comparable securities:",
        report["comparable_estimate"]["comparable_security_count"],
    )
    print(
        "Effective sample size:",
        f'{report["comparable_estimate"]["effective_sample_size"]:.4f}',
    )
    print("Evidence status:", report["comparable_estimate"]["status"])
    print()
    print("STRUCTURED EVIDENCE REPORT")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
