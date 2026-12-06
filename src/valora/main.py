"""VALORA CLI for NSE comparable-yield reporting and synthetic calibration evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import resources
import json
import sys
from pathlib import Path

from valora.comparables.nse_selection import (
    NSESelectionConfig,
    select_nse_comparables,
)
from valora.data.nse_csv import NSE_SOURCE_URL, is_valid_isin, load_nse_snapshot
from valora.inference.calibration import (
    CalibrationEvaluationReport,
    run_default_calibration_evaluation,
)
from valora.inference.nse_yield import estimate_nse_comparable_yield


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "nse_corporate_bond_trades.csv"

TARGET_ISIN = "INE556F08LA4"

DEFAULT_ISSUER_KEY_BY_ISIN = {
    "INE556F08LA4": "small industries development bank of india",
    "INE556F08LG1": "small industries development bank of india",
    "INE556F08KR0": "small industries development bank of india",
}


def resolve_default_data_path() -> Path:
    """Resolve the bundled NSE CSV snapshot across repo, Docker, and installed runs."""
    candidates = (
        DEFAULT_DATA_PATH,
        Path.cwd() / "data" / "raw" / "nse_corporate_bond_trades.csv",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    packaged = Path(
        str(resources.files("valora.data").joinpath("nse_corporate_bond_trades.csv"))
    )
    if packaged.is_file():
        return packaged
    return DEFAULT_DATA_PATH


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

    normalized: dict[str, str] = {}
    for isin, issuer in mapping.items():
        if (
            not isinstance(isin, str)
            or not isinstance(issuer, str)
            or not isin.strip()
            or not issuer.strip()
        ):
            raise ValueError(
                "Every issuer mapping entry must contain non-empty string keys and values."
            )
        norm_isin = isin.strip().upper()
        if not is_valid_isin(norm_isin):
            raise ValueError(f"Invalid ISIN in issuer mapping: {isin!r}")
        norm_issuer = issuer.strip()
        if norm_isin in normalized:
            raise ValueError(f"Duplicate normalized ISIN in issuer mapping: {norm_isin}")
        normalized[norm_isin] = norm_issuer

    return normalized


def build_nse_report(
    data_path: str | Path | None = None,
    target_isin: str = TARGET_ISIN,
    issuer_key_by_isin: dict[str, str] | None = None,
    minimum_comparables: int = 3,
    selection_config: NSESelectionConfig | None = None,
) -> dict:
    """Build an auditable comparable-yield report for a selected target ISIN."""
    source_path = Path(data_path) if data_path is not None else resolve_default_data_path()
    mapping = (
        dict(issuer_key_by_isin)
        if issuer_key_by_isin is not None
        else dict(DEFAULT_ISSUER_KEY_BY_ISIN)
    )
    config = selection_config or NSESelectionConfig()

    snapshot = load_nse_snapshot(source_path)
    selection = select_nse_comparables(
        snapshot=snapshot,
        target_isin=target_isin,
        issuer_key_by_isin=mapping,
        config=config,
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
            "max_maturity_gap_days": config.max_maturity_gap_days,
            "max_coupon_gap_pct": config.max_coupon_gap_pct,
            "maturity_scale_days": config.maturity_scale_days,
            "coupon_scale_pct": config.coupon_scale_pct,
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


def _print_nse_report(report: dict) -> None:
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


def _print_calibration_report(cal_report: CalibrationEvaluationReport) -> None:
    base = cal_report.baseline_metrics
    print()
    print("=" * 72)
    print("VALORA — SYNTHETIC SPLIT CONFORMAL CALIBRATION EVALUATION")
    print("=" * 72)
    print("Note: Synthetic simulation with disjoint issuer groups & time windows.")
    print("Caveat: Shared issuer profiles create within-issuer dependence (not real-market coverage).")
    print(
        f"Leakage checks passed: {cal_report.leakage_checks_passed} "
        f"({len(cal_report.verified_leakage_checks)} guards verified)"
    )
    print(
        f"Calibration targets: {cal_report.calibration_total_targets} total | "
        f"{cal_report.calibration_sample_size} non-abstained | "
        f"{cal_report.calibration_abstained_count} abstained"
    )
    print(f"Nominal coverage: {cal_report.nominal_coverage:.1%}")
    if cal_report.conformal_radius_bps is not None:
        print(f"Conformal half-width radius: {cal_report.conformal_radius_bps:.2f} bps")
    print(
        f"Held-out baseline test: {base.evaluation_sample_size} targets | "
        f"{base.evaluated_non_abstained_count} valued/low-evidence | "
        f"{base.abstention_count} abstained"
    )
    if base.conformal_coverage_non_abstained is not None:
        print(
            f"Conformal coverage (non-abstained): {base.conformal_coverage_non_abstained:.2%} "
            f"(overall incl. abstentions: {base.conformal_coverage_overall:.2%})"
        )
    if base.bootstrap_coverage_non_abstained is not None:
        print(
            f"Uncalibrated bootstrap coverage (non-abstained): "
            f"{base.bootstrap_coverage_non_abstained:.2%}"
        )
    if base.yield_mae_bps is not None and base.yield_rmse_bps is not None:
        print(
            f"Point-estimate yield MAE: {base.yield_mae_bps:.2f} bps | "
            f"RMSE: {base.yield_rmse_bps:.2f} bps"
        )
    if base.price_mae is not None and base.price_rmse is not None:
        print(
            f"Point-estimate price MAE: {base.price_mae:.4f} | "
            f"RMSE: {base.price_rmse:.4f}"
        )
    if base.conformal_mean_yield_width_bps is not None and base.conformal_median_yield_width_bps is not None:
        print(
            f"Conformal yield width mean/median: "
            f"{base.conformal_mean_yield_width_bps:.2f} / "
            f"{base.conformal_median_yield_width_bps:.2f} bps"
        )
    if base.conformal_mean_price_width is not None and base.conformal_median_price_width is not None:
        print(
            f"Conformal price width mean/median: "
            f"{base.conformal_mean_price_width:.4f} / "
            f"{base.conformal_median_price_width:.4f}"
        )
    print("Coverage by maturity bucket (non-abstained):")
    for item in base.coverage_by_maturity_bucket:
        cov = (
            f"{item.conformal_coverage_non_abstained:.2%}"
            if item.conformal_coverage_non_abstained is not None
            else "N/A"
        )
        print(
            f"  - {item.bucket}: {cov} "
            f"(n={item.non_abstained_count}, abstained={item.abstention_count})"
        )
    print("Coverage by liquidity bucket (non-abstained):")
    for item in base.coverage_by_liquidity_bucket:
        cov = (
            f"{item.conformal_coverage_non_abstained:.2%}"
            if item.conformal_coverage_non_abstained is not None
            else "N/A"
        )
        print(
            f"  - {item.bucket}: {cov} "
            f"(n={item.non_abstained_count}, abstained={item.abstention_count})"
        )
    print("Coverage by evidence status (non-abstained):")
    for item in base.coverage_by_evidence_status:
        cov = (
            f"{item.conformal_coverage_non_abstained:.2%}"
            if item.conformal_coverage_non_abstained is not None
            else "N/A"
        )
        print(
            f"  - {item.bucket}: {cov} "
            f"(n={item.non_abstained_count}, abstained={item.abstention_count})"
        )
    if cal_report.shifted_regime_metrics is not None:
        shift = cal_report.shifted_regime_metrics
        if shift.conformal_coverage_non_abstained is not None:
            print(
                f"Regime-shift coverage (non-abstained): "
                f"{shift.conformal_coverage_non_abstained:.2%} "
                f"(yield MAE {shift.yield_mae_bps:.2f} bps)"
            )
    print("Calibration table (nominal -> empirical non-abstained):")
    for row in cal_report.calibration_table:
        emp = (
            f"{row.empirical_coverage_non_abstained:.2%}"
            if row.empirical_coverage_non_abstained is not None
            else "N/A"
        )
        rad = f"{row.nonconformity_radius_bps:.2f} bps" if row.nonconformity_radius_bps is not None else "N/A"
        print(f"  - {row.nominal_coverage:.0%}: empirical {emp} (radius {rad})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="valora-demo",
        description="VALORA: auditable illiquid bond comparable-yield and calibration analysis.",
    )
    parser.add_argument(
        "--target-isin",
        default=TARGET_ISIN,
        help=f"Target bond ISIN (default: {TARGET_ISIN})",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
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
        "--max-maturity-gap-days",
        type=int,
        default=730,
        help="Maximum maturity gap in days for NSE comparable eligibility (default: 730).",
    )
    parser.add_argument(
        "--max-coupon-gap-pct",
        type=float,
        default=2.0,
        help="Maximum coupon gap in percentage points for NSE eligibility (default: 2.0).",
    )
    parser.add_argument(
        "--maturity-scale-days",
        type=float,
        default=365.0,
        help="Gaussian maturity similarity scale in days (default: 365.0).",
    )
    parser.add_argument(
        "--coupon-scale-pct",
        type=float,
        default=1.0,
        help="Gaussian coupon similarity scale in percentage points (default: 1.0).",
    )
    parser.add_argument(
        "--calibration",
        action="store_true",
        help="Run the synthetic split-conformal calibration evaluation report.",
    )
    parser.add_argument(
        "--evaluate-all",
        action="store_true",
        help="Run both the NSE comparable-yield report and synthetic calibration evaluation.",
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
        if args.calibration and not args.evaluate_all:
            cal_report = run_default_calibration_evaluation()
            if args.json:
                print(json.dumps(asdict(cal_report), indent=2))
            else:
                _print_calibration_report(cal_report)
            return 0

        selection_config = NSESelectionConfig(
            max_maturity_gap_days=args.max_maturity_gap_days,
            max_coupon_gap_pct=args.max_coupon_gap_pct,
            maturity_scale_days=args.maturity_scale_days,
            coupon_scale_pct=args.coupon_scale_pct,
        )
        issuer_mapping = load_issuer_mapping(args.issuer_map)
        report = build_nse_report(
            data_path=args.data,
            target_isin=args.target_isin,
            issuer_key_by_isin=issuer_mapping,
            minimum_comparables=args.minimum_comparables,
            selection_config=selection_config,
        )

        if args.evaluate_all:
            cal_report = run_default_calibration_evaluation()
            if args.json:
                print(
                    json.dumps(
                        {
                            "nse_report": report,
                            "synthetic_calibration_evaluation": asdict(cal_report),
                        },
                        indent=2,
                    )
                )
            else:
                _print_nse_report(report)
                _print_calibration_report(cal_report)
            return 0

    except (ValueError, OSError) as exc:
        print(f"VALORA input error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    _print_nse_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
