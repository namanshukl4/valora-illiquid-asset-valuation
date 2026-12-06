"""Systematic verification of all 22 VALORA domain, statistical, and CLI invariants."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from valora.comparables.nse_selection import NSESelectionConfig, select_nse_comparables
from valora.comparables.weighting import WeightingConfig, weight_comparables
from valora.core.models import Bond, TradeObservation, ValuationRequest
from valora.data.evaluation import SyntheticMarketConfig, generate_synthetic_evaluation_dataset
from valora.data.nse_csv import load_nse_snapshot
from valora.inference.calibration import (
    SplitConformalConfig,
    evaluate_conformal_calibration,
    fit_split_conformal_calibrator,
)
from valora.inference.nse_yield import estimate_nse_comparable_yield
from valora.inference.uncertainty import BootstrapConfig, estimate_yield_with_uncertainty
from valora.main import DEFAULT_ISSUER_KEY_BY_ISIN, build_nse_report, main as cli_main
from valora.pricing.cashflows import CashFlow, generate_cashflows
from valora.pricing.discounting import discount_cashflows
from valora.pricing.engine import ValuationEngineConfig, value_bond
from valora.reliability.diagnostics import ReliabilityConfig, assess_reliability


def _bond(security_id: str = "TARGET-01", **overrides) -> Bond:
    payload = {
        "security_id": security_id,
        "issuer": "Issuer Alpha",
        "sector": "Infrastructure",
        "rating": "AA",
        "face_value": 1000.0,
        "coupon_rate": 0.08,
        "maturity_years": 5,
    }
    payload.update(overrides)
    return Bond(**payload)


def _obs(tx_id: str, sec_id: str, **overrides) -> TradeObservation:
    payload = {
        "transaction_id": tx_id,
        "security_id": sec_id,
        "issuer": "Issuer Alpha",
        "sector": "Infrastructure",
        "rating": "AA",
        "face_value": 1000.0,
        "coupon_rate": 0.08,
        "maturity_years": 5,
        "annual_yield": 0.085,
        "age_days": 15,
        "liquidity_score": 0.9,
        "quality_score": 0.9,
    }
    payload.update(overrides)
    return TradeObservation(**payload)


# Invariant 1: No target self-comparison.
def test_inv_01_no_target_self_comparison():
    target = _bond("BOND-SELF")
    observations = (
        _obs("TX-SELF", "bond-self", annual_yield=0.20),
        _obs("TX-1", "BOND-OTHER-1", annual_yield=0.085),
        _obs("TX-2", "BOND-OTHER-2", annual_yield=0.086),
        _obs("TX-3", "BOND-OTHER-3", annual_yield=0.087),
    )
    weighting = weight_comparables(target, observations)
    assert all(c.security_id.casefold() != "bond-self" for c in weighting.comparables)

    outcome = value_bond(ValuationRequest(bond=target, benchmark_yield=0.065, observations=observations))
    assert outcome.status == "VALUED"
    assert outcome.valuation is not None
    assert outcome.valuation.comparable_count == 3
    assert any("self-observation" in msg.lower() for msg in outcome.reasons)

    # All-self observations must abstain cleanly.
    self_only = value_bond(
        ValuationRequest(bond=target, benchmark_yield=0.065, observations=(_obs("TX-SELF", "BOND-SELF"),))
    )
    assert self_only.status == "ABSTAINED"
    assert self_only.valuation is None


# Invariant 2: No negative comparable weights.
def test_inv_02_no_negative_comparable_weights():
    target = _bond()
    observations = (
        _obs("TX-1", "S1", liquidity_score=0.0),
        _obs("TX-2", "S2", quality_score=0.2, age_days=200),
        _obs("TX-3", "S3", rating="BBB", sector="Power", maturity_years=15),
    )
    weighting = weight_comparables(target, observations)
    assert all(item.raw_weight >= 0.0 and item.normalized_weight >= 0.0 for item in weighting.comparables)


# Invariant 3: Normalized weights sum to one within numerical tolerance.
def test_inv_03_normalized_weights_sum_to_one():
    target = _bond()
    observations = tuple(_obs(f"TX-{i}", f"S-{i}", age_days=i * 10) for i in range(1, 7))
    weighting = weight_comparables(target, observations)
    assert sum(item.normalized_weight for item in weighting.comparables) == pytest.approx(1.0, abs=1e-12)


# Invariant 4: No NaN or infinite weights.
def test_inv_04_no_nan_or_infinite_weights():
    target = _bond()
    observations = tuple(_obs(f"TX-{i}", f"S-{i}", coupon_rate=0.01 * i) for i in range(1, 6))
    weighting = weight_comparables(target, observations)
    for item in weighting.comparables:
        assert math.isfinite(item.similarity)
        assert math.isfinite(item.recency)
        assert math.isfinite(item.raw_weight)
        assert math.isfinite(item.normalized_weight)
    assert math.isfinite(weighting.effective_sample_size)


# Invariant 5: Deterministic output for fixed inputs and random seeds (including input permutation).
def test_inv_05_deterministic_output_across_runs_and_permutations():
    target = _bond()
    obs = (
        _obs("TX-A", "S-A", annual_yield=0.084),
        _obs("TX-B", "S-B", annual_yield=0.086),
        _obs("TX-C", "S-C", annual_yield=0.088),
        _obs("TX-D", "S-D", annual_yield=0.090),
    )
    req1 = ValuationRequest(bond=target, benchmark_yield=0.065, observations=obs)
    req2 = ValuationRequest(bond=target, benchmark_yield=0.065, observations=tuple(reversed(obs)))
    cfg = ValuationEngineConfig(bootstrap=BootstrapConfig(draws=500, seed=99))
    assert value_bond(req1, cfg) == value_bond(req2, cfg)


# Invariant 6: Invalid yield domains are rejected.
@pytest.mark.parametrize("bad_yield", [-1.0, -0.99, 5.0, float("nan"), float("inf"), float("-inf")])
def test_inv_06_invalid_yield_domains_rejected(bad_yield):
    with pytest.raises(ValidationError):
        _obs("TX-BAD", "S-BAD", annual_yield=bad_yield)


# Invariant 7: Invalid discounting domains are rejected.
@pytest.mark.parametrize("bad_discount_yield", [-1.0, -1.5, float("nan"), float("inf")])
def test_inv_07_invalid_discounting_domains_rejected(bad_discount_yield):
    cashflows = generate_cashflows(_bond())
    with pytest.raises(ValueError):
        discount_cashflows(cashflows, bad_discount_yield)


# Invariant 8: Cash-flow dates/periods and maturity conventions are validated.
def test_inv_08_cashflow_periods_and_maturity_validated():
    with pytest.raises(ValidationError):
        _bond(maturity_years=0)
    with pytest.raises(ValidationError):
        _bond(maturity_years=-3)
    with pytest.raises(ValidationError):
        _bond(maturity_years=True)
    with pytest.raises(ValueError):
        discount_cashflows((CashFlow(period=0, amount=100.0),), 0.05)
    with pytest.raises(ValueError):
        discount_cashflows((CashFlow(period=1, amount=-1.0),), 0.05)


# Invariant 9: Stale observations cannot enter a valid comparable set.
def test_inv_09_stale_observations_excluded():
    target = _bond()
    observations = (
        _obs("TX-1", "S-1", age_days=10, annual_yield=0.085),
        _obs("TX-2", "S-2", age_days=20, annual_yield=0.086),
        _obs("TX-3", "S-3", age_days=30, annual_yield=0.087),
        _obs("TX-STALE", "S-STALE", age_days=400, annual_yield=0.45),
    )
    outcome = value_bond(ValuationRequest(bond=target, benchmark_yield=0.065, observations=observations))
    assert outcome.valuation is not None
    assert outcome.valuation.comparable_count == 3
    assert outcome.valuation.estimated_yield < 0.10


# Invariant 10: Zero-evidence cases abstain.
def test_inv_10_zero_evidence_abstains():
    target = _bond()
    zero_req = ValuationRequest(
        bond=target,
        benchmark_yield=0.065,
        observations=(_obs("TX-1", "S-1", quality_score=0.0),),
    )
    outcome = value_bond(zero_req)
    assert outcome.status == "ABSTAINED"
    assert outcome.valuation is None

    snapshot = load_nse_snapshot(Path("data/raw/nse_corporate_bond_trades.csv"))
    selection = select_nse_comparables(
        snapshot,
        "INE556F08LA4",
        {"INE556F08LA4": "SIDBI"},
    )
    nse_est = estimate_nse_comparable_yield(selection)
    assert nse_est.status == "NO_EVIDENCE"
    assert nse_est.comparable_yield_pct is None


# Invariant 11: Insufficient evidence is clearly marked.
def test_inv_11_insufficient_evidence_marked():
    target = _bond()
    req = ValuationRequest(
        bond=target,
        benchmark_yield=0.065,
        observations=(_obs("TX-1", "S-1"), _obs("TX-2", "S-2")),
    )
    outcome = value_bond(req)
    assert outcome.status == "LOW_EVIDENCE"
    assert outcome.valuation is not None


# Invariant 12: Effective sample size never exceeds positive-weight observation count.
def test_inv_12_ess_never_exceeds_positive_weight_count():
    target = _bond()
    observations = (
        _obs("TX-1", "S-1", quality_score=1.0),
        _obs("TX-2", "S-2", quality_score=0.5),
        _obs("TX-3", "S-3", quality_score=0.0),
    )
    weighting = weight_comparables(target, observations)
    positive_count = sum(1 for item in weighting.comparables if item.normalized_weight > 0.0)
    assert weighting.effective_sample_size <= positive_count + 1e-12


# Invariant 13: Concentrated weights trigger reliability diagnostic.
def test_inv_13_concentrated_weights_trigger_diagnostic():
    target = _bond()
    observations = (
        _obs("TX-DOM", "S-1", quality_score=1.0, liquidity_score=1.0),
        _obs("TX-TINY1", "S-2", quality_score=0.01, liquidity_score=0.01),
        _obs("TX-TINY2", "S-3", quality_score=0.01, liquidity_score=0.01),
    )
    weighting = weight_comparables(target, observations)
    assessment = assess_reliability(observations, weighting)
    assert assessment.status == "LOW_EVIDENCE"
    assert assessment.maximum_weight_share > 0.75
    assert any("total weight" in r.lower() for r in assessment.reasons)


# Invariant 14: Outliers are detected under MAD methodology without silent removal.
def test_inv_14_outliers_detected_not_removed():
    target = _bond()
    observations = (
        _obs("TX-1", "S-1", annual_yield=0.085),
        _obs("TX-2", "S-2", annual_yield=0.086),
        _obs("TX-3", "S-3", annual_yield=0.087),
        _obs("TX-4", "S-4", annual_yield=0.0855),
        _obs("TX-OUT", "S-OUT", annual_yield=0.35),
    )
    weighting = weight_comparables(target, observations)
    assessment = assess_reliability(observations, weighting)
    assert "TX-OUT" in assessment.outlier_transaction_ids
    assert assessment.usable_comparable_count == 5


# Invariant 15: Duplicate or conflicting observations are handled deterministically.
def test_inv_15_duplicate_or_conflicting_observations_rejected_deterministically():
    target = _bond()
    dup_obs = (_obs("TX-DUP", "S-1"), _obs("TX-DUP", "S-2"))
    with pytest.raises(ValidationError, match="unique"):
        ValuationRequest(bond=target, benchmark_yield=0.065, observations=dup_obs)


# Invariant 16: No fabricated confidence intervals are produced.
def test_inv_16_no_fabricated_confidence_intervals():
    report = build_nse_report()
    assert report["comparable_estimate"]["interval"] is None
    assert "not a confidence interval" in report["comparable_estimate"]["interval_note"].lower()

    # Sparse calibration set refuses to fabricate calibrated conformal interval.
    sparse_cal = fit_split_conformal_calibrator([0.001, 0.002], SplitConformalConfig(alpha=0.10))
    assert sparse_cal.is_calibrated is False
    assert sparse_cal.nonconformity_radius is None


# Invariant 17: No target leakage in calibration evaluation.
def test_inv_17_no_target_leakage_in_calibration_evaluation():
    dataset = generate_synthetic_evaluation_dataset(
        SyntheticMarketConfig(seed=77, calibration_targets=25, test_targets=30, shifted_targets=10)
    )
    cal_issuers = {s.issuer_group for s in dataset.calibration_samples}
    test_issuers = {s.issuer_group for s in dataset.test_samples}
    shift_issuers = {s.issuer_group for s in dataset.shifted_samples}
    assert not (cal_issuers & test_issuers)
    assert not (cal_issuers & shift_issuers)

    report = evaluate_conformal_calibration(dataset)
    assert report.leakage_checks_passed is True


# Invariant 18: No issuer inference from an ISIN prefix.
def test_inv_18_no_issuer_inference_from_isin_prefix():
    snapshot = load_nse_snapshot(Path("data/raw/nse_corporate_bond_trades.csv"))
    # Even though INE556F08KP4 shares the INE556F prefix with SIDBI, it is NOT mapped in default map
    # and therefore MUST be rejected as "issuer key not supplied".
    selection = select_nse_comparables(snapshot, "INE556F08LA4", DEFAULT_ISSUER_KEY_BY_ISIN)
    rejected_by_isin = {r.isin: r.reason for r in selection.rejected}
    assert rejected_by_isin["INE556F08KP4"] == "issuer key not supplied"


# Invariant 19: Invalid configuration values are rejected.
def test_inv_19_invalid_configuration_values_rejected():
    with pytest.raises(ValueError):
        WeightingConfig(maturity_scale_years=float("nan"))
    with pytest.raises(ValueError):
        WeightingConfig(same_issuer_factor=True)
    with pytest.raises(ValueError):
        ReliabilityConfig(min_comparables=True)
    with pytest.raises(ValueError):
        BootstrapConfig(alpha=1.2)
    with pytest.raises(ValueError):
        NSESelectionConfig(max_coupon_gap_pct=-1.0)
    with pytest.raises(ValueError):
        SplitConformalConfig(alpha=0.0)


# Invariant 20: CLI errors return nonzero exit codes.
def test_inv_20_cli_errors_return_nonzero_exit_codes(tmp_path):
    assert cli_main(["--target-isin", "BAD_ISIN"]) == 2
    assert cli_main(["--data", str(tmp_path / "missing.csv")]) == 2
    bad_map = tmp_path / "bad_map.json"
    bad_map.write_text('{"INVALID": "ISSUER"}', encoding="utf-8")
    assert cli_main(["--issuer-map", str(bad_map)]) == 2


# Invariant 21: JSON output remains parseable.
def test_inv_21_json_output_remains_parseable(capsys):
    exit_code = cli_main(["--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["target"]["isin"] == "INE556F08LA4"

    exit_cal = cli_main(["--calibration", "--json"])
    assert exit_cal == 0
    cal_parsed = json.loads(capsys.readouterr().out)
    assert cal_parsed["is_calibrated"] is True


# Invariant 22: Application runs without external credentials or network access.
def test_inv_22_runs_without_external_credentials(monkeypatch):
    for key in ("AWS_ACCESS_KEY_ID", "OPENAI_API_KEY", "API_KEY", "DATABASE_URL"):
        monkeypatch.delenv(key, raising=False)
    assert cli_main(["--evaluate-all", "--json"]) == 0
