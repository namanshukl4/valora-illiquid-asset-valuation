"""VALORA CLI for reproducible NSE corporate-bond comparable analysis."""

import argparse
import json
import sys
from pathlib import Path

from valora.comparables.nse_selection import select_nse_comparables
from valora.data.nse_csv import NSE_SOURCE_URL, load_nse_snapshot
from valora.inference.nse_yield import estimate_nse_comparable_yield


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "nse_corporate_bond_trades.csv"

TARGET_ISIN = "INE556F08LA4"

DEFAULT_ISSUER_KEY_BY_ISIN = {
    "INE556F08LA4": "small industries development bank of india",
    "INE556F08LG1": "small industries development bank of india",
    "INE556F08KR0": "small industries development bank of india",
}


def load_issuer_mapping(mapping_path: str | Path | None) -> dict[str, str]:
    """Load an explicit ISIN-to-issuer mapping, or use the bundled demo mapping."""
    if mapping_path is None:
        return dict(DEFAULT_ISSUER_KEY_BY_ISIN)

    path = Path(mapping_path)
    try:
        mapping = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load issuer mapping from {path}: {exc}") from exc

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Issuer mapping must be a non-empty JSON object.")

    if any(
        not isinstance(isin, str)
        or not isinstance(issuer, str)
        or not isin.strip()
        or not issuer.strip()
        for isin, issuer in mapping.items()
    ):
        raise ValueError("Every issuer mapping entry must contain non-empty string keys and values.")

    return mapping


def build_nse_report(
    data_path: str | Path | None = None,
    target_isin: str = TARGET_ISIN,
    issuer_key_by_isin: dict[str, str] | None = None,
    minimum_comparables: int = 3,
) -> dict:
    """Build an auditable comparable-yield report for a selected target ISIN."""
    source_path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    mapping = (
        dict(issuer_key_by_isin)
        if issuer_key_by_isin is not None
        else dict(DEFAULT_ISSUER_KEY_BY_ISIN)
    )

    snapshot = load_nse_snapshot(source_path)
    selection = select_nse_comparables(
        snapshot=snapshot,
        target_isin=target_isin,
        issuer_key_by_isin=mapping,
    )
    estimate = estimate_nse_comparable_yield(
        selection,
        minimum_comparables=minimum_comparables,
    )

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
            "update_frequency_note": "NSE reporting is not a real-time transaction feed.",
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
            "minimum_comparables": minimum_comparables,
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
            "observed_weighted_average_yield_pct": target.weighted_average_yield_pct,
            "reported_trade_count": target.trade_count,
            "reported_value_crore": target.value_crore,
        },
        "comparable_estimate": {
            "target_observed_yield_pct": estimate.observed_target_yield_pct,
            "similarity_weighted_comparable_yield_pct": estimate.comparable_yield_pct,
            "comparable_yield_min_pct": estimate.comparable_yield_min_pct,
            "comparable_yield_max_pct": estimate.comparable_yield_max_pct,
            "difference_from_target_bps": estimate.difference_from_target_bps,
            "comparable_security_count": estimate.comparable_count,
            "effective_sample_size": estimate.effective_sample_size,
            "status": estimate.status,
            "interval": None,
            "interval_note": (
                "Not estimated: the observed yield range is not a confidence interval "
                "because the inputs are aggregate security-level rows, not independent "
                "transaction-level observations."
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
                "weighted_average_price": item.record.weighted_average_price,
                "weighted_average_yield_pct": item.record.weighted_average_yield_pct,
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
            "Issuer identity is supplied explicitly; it is never inferred from an ISIN.",
            "The result is limited to securities with supplied issuer mappings.",
            "The source does not provide all bond cash-flow conventions or credit fields.",
            "No confidence interval, benchmark spread, or fair value is inferred.",
            "The comparable yield is a cross-check, not a calibrated fair-value claim.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="valora-demo",
        description="VALORA: auditable illiquid bond comparable-yield analysis.",
    )
    parser.add_argument(
        "--target-isin",
        default=TARGET_ISIN,
        help=f"Target bond ISIN (default: {TARGET_ISIN})",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the NSE corporate-bond CSV snapshot.",
    )
    parser.add_argument(
        "--issuer-map",
        type=Path,
        help="JSON file mapping ISINs to explicit issuer names.",
    )
    parser.add_argument(
        "--minimum-comparables",
        type=int,
        default=3,
        help="Minimum comparable count for SUFFICIENT_COMPARABLES status (default: 3).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON only.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.minimum_comparables < 1:
        parser.error("--minimum-comparables must be at least 1.")

    try:
        issuer_mapping = load_issuer_mapping(args.issuer_map)
        report = build_nse_report(
            data_path=args.data,
            target_isin=args.target_isin,
            issuer_key_by_isin=issuer_mapping,
            minimum_comparables=args.minimum_comparables,
        )
    except (ValueError, OSError) as exc:
        print(f"VALORA input error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    estimate = report["comparable_estimate"]
    target = report["target"]

    print("=" * 72)
    print("VALORA — Probabilistic Valuation & Uncertainty Intelligence Engine")
    print("=" * 72)
    print("DATA: NSE CORPORATE BOND MARKET SNAPSHOT")
    print(f"Snapshot date: {report['data_source']['retrieved_on']}")
    print(f"Snapshot records: {report['data_source']['record_count']}")
    print(f"Snapshot SHA-256: {report['data_source']['sha256']}")
    print()
    print(f"Target ISIN: {target['isin']}")
    print(f"Description: {target['descriptor']}")
    print(f"Observed target WAP: {target['observed_weighted_average_price']}")
    target_yield = estimate["target_observed_yield_pct"]
    comparable_yield = estimate["similarity_weighted_comparable_yield_pct"]
    difference_bps = estimate["difference_from_target_bps"]

    print(
        "Observed target YTM: "
        f"{target_yield:.4f}%" if target_yield is not None
        else "Observed target YTM: unavailable"
    )
    if comparable_yield is None:
        print("Similarity-weighted comparable YTM: unavailable (no eligible comparables)")
    else:
        print(f"Similarity-weighted comparable YTM: {comparable_yield:.4f}%")

    if difference_bps is None:
        print("Difference from target: unavailable")
    else:
        print(f"Difference from target: {difference_bps:.2f} bps")

    print(f"Comparable securities: {estimate['comparable_security_count']}")
    print(f"Effective sample size: {estimate['effective_sample_size']:.4f}")
    print(f"Evidence status: {estimate['status']}")
    print()
    print("SELECTED COMPARABLES")
    for item in report["selected_comparables"]:
        print(
            f"- {item['isin']} | YTM {item['weighted_average_yield_pct']:.4f}% "
            f"| similarity {item['similarity_score']:.4f}"
        )
    print()
    print("UNCERTAINTY")
    print(estimate["interval_note"])
    print()
    print("LIMITATIONS")
    for limitation in report["limitations"]:
        print(f"- {limitation}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
