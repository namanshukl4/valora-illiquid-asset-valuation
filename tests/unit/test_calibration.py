"""Tests for split conformal calibration, leakage guards, sparse handling, and metrics."""

from __future__ import annotations

from dataclasses import replace

import pytest

from valora.core.models import Bond, TradeObservation, ValuationRequest
from valora.data.evaluation import (
    SyntheticMarketConfig,
    generate_synthetic_evaluation_dataset,
)
from valora.inference.calibration import (
    SplitConformalConfig,
    apply_conformal_calibration,
    evaluate_conformal_calibration,
    fit_split_conformal_calibrator,
    run_default_calibration_evaluation,
)
from valora.pricing.engine import value_bond


def test_finite_sample_conformal_quantile_calculation():
    # n=9, alpha=0.10 -> k = ceil((9+1)*0.90) = 9 -> sorted_scores[8] (max)
    scores = [0.009, 0.001, 0.005, 0.003, 0.007, 0.002, 0.004, 0.006, 0.008]
    calibrator = fit_split_conformal_calibrator(
        scores,
        SplitConformalConfig(alpha=0.10, min_calibration_samples=9),
    )
    assert calibrator.is_calibrated is True
    assert calibrator.quantile_rank == 9
    assert calibrator.nonconformity_radius == pytest.approx(0.009)


def test_sparse_calibration_samples_refuse_calibrated_interval():
    # n=5, alpha=0.10 -> k = ceil(6 * 0.9) = 6 > 5 -> cannot calibrate finite interval
    calibrator = fit_split_conformal_calibrator(
        [0.001, 0.002, 0.003, 0.004, 0.005],
        SplitConformalConfig(alpha=0.10, min_calibration_samples=5),
    )
    assert calibrator.is_calibrated is False
    assert calibrator.nonconformity_radius is None
    assert calibrator.quantile_rank == 6
    assert calibrator.insufficiency_reason is not None

    empty_cal = fit_split_conformal_calibrator([], SplitConformalConfig(alpha=0.10))
    assert empty_cal.is_calibrated is False
    assert empty_cal.nonconformity_radius is None


def test_apply_conformal_calibration_preserves_abstention_and_semantics():
    bond = Bond(
        security_id="B-1",
        issuer="Issuer A",
        sector="Infrastructure",
        rating="AA",
        coupon_rate=0.08,
        maturity_years=5,
    )
    obs = tuple(
        TradeObservation(
            transaction_id=f"TX-{i}",
            security_id=f"COMP-{i}",
            issuer="Issuer A",
            sector="Infrastructure",
            rating="AA",
            coupon_rate=0.08,
            maturity_years=5,
            annual_yield=0.085 + 0.001 * i,
            age_days=10,
            liquidity_score=0.9,
            quality_score=0.9,
        )
        for i in range(4)
    )
    outcome = value_bond(ValuationRequest(bond=bond, benchmark_yield=0.065, observations=obs))
    calibrator = fit_split_conformal_calibrator(
        [0.005] * 25,
        SplitConformalConfig(alpha=0.10, min_calibration_samples=20),
    )
    combined = apply_conformal_calibration(outcome, bond, calibrator)

    assert combined.is_calibrated is True
    assert combined.indicative_point_yield == pytest.approx(outcome.valuation.estimated_yield)
    assert combined.bootstrap_dispersion_price_interval == (
        outcome.valuation.lower_bound,
        outcome.valuation.upper_bound,
    )
    assert combined.calibrated_prediction_interval is not None
    assert (
        combined.calibrated_prediction_interval.lower_price
        <= combined.indicative_fair_value
        <= combined.calibrated_prediction_interval.upper_price
    )

    # Abstention never yields a calibrated interval.
    stale_obs = (obs[0].model_copy(update={"age_days": 900}),)
    abstained = value_bond(ValuationRequest(bond=bond, benchmark_yield=0.065, observations=stale_obs))
    abstained_combined = apply_conformal_calibration(abstained, bond, calibrator)
    assert abstained_combined.evidence_status == "ABSTAINED"
    assert abstained_combined.calibrated_prediction_interval is None
    assert abstained_combined.indicative_fair_value is None


def test_evaluation_dataset_prevents_self_comparison_and_future_leakage():
    dataset = generate_synthetic_evaluation_dataset(SyntheticMarketConfig(seed=42))
    for partition in (
        dataset.calibration_samples,
        dataset.test_samples,
        dataset.shifted_samples,
    ):
        for sample in partition:
            target_id = sample.request.bond.security_id.casefold()
            for obs, obs_day in zip(sample.request.observations, sample.observation_days):
                assert obs.security_id.casefold() != target_id
                assert obs_day <= sample.valuation_day
                assert obs.age_days >= 0


def test_evaluate_conformal_calibration_rejects_overlapping_issuers():
    dataset = generate_synthetic_evaluation_dataset(
        SyntheticMarketConfig(seed=10, calibration_targets=25, test_targets=25, shifted_targets=10)
    )
    leaked_sample = replace(
        dataset.test_samples[0],
        issuer_group=dataset.calibration_samples[0].issuer_group,
    )
    leaked_dataset = replace(
        dataset,
        test_samples=(leaked_sample,) + dataset.test_samples[1:],
    )
    with pytest.raises(ValueError, match="pairwise disjoint issuer groups"):
        evaluate_conformal_calibration(leaked_dataset)

    # Pairwise overlap between baseline-test and shifted-test must also be rejected.
    shift_leaked = replace(
        dataset.shifted_samples[0],
        issuer_group=dataset.test_samples[0].issuer_group,
    )
    shift_leaked_dataset = replace(
        dataset,
        shifted_samples=(shift_leaked,) + dataset.shifted_samples[1:],
    )
    with pytest.raises(ValueError, match="pairwise disjoint issuer groups"):
        evaluate_conformal_calibration(shift_leaked_dataset)


def test_evaluate_conformal_calibration_rejects_forbidden_comparable_issuer():
    dataset = generate_synthetic_evaluation_dataset(
        SyntheticMarketConfig(seed=11, calibration_targets=25, test_targets=25, shifted_targets=10)
    )
    target_sample = dataset.test_samples[0]
    forbidden_obs = target_sample.request.observations[0].model_copy(
        update={"issuer": dataset.calibration_samples[0].issuer_group}
    )
    bad_request = target_sample.request.model_copy(
        update={"observations": (forbidden_obs,) + target_sample.request.observations[1:]}
    )
    bad_sample = replace(target_sample, request=bad_request)
    bad_dataset = replace(dataset, test_samples=(bad_sample,) + dataset.test_samples[1:])

    with pytest.raises(ValueError, match="Forbidden comparable issuer"):
        evaluate_conformal_calibration(bad_dataset)


def test_evaluate_conformal_calibration_rejects_overlapping_partition_windows():
    dataset = generate_synthetic_evaluation_dataset(
        SyntheticMarketConfig(seed=12, calibration_targets=25, test_targets=25, shifted_targets=10)
    )
    cal_max_day = max(s.valuation_day for s in dataset.calibration_samples)
    test_sample = dataset.test_samples[0]
    shifted_obs_days = tuple(cal_max_day - obs.age_days for obs in test_sample.request.observations)
    overlapping_test = replace(
        test_sample,
        valuation_day=cal_max_day,
        observation_days=shifted_obs_days,
    )
    bad_dataset = replace(dataset, test_samples=(overlapping_test,) + dataset.test_samples[1:])

    with pytest.raises(ValueError, match="Overlapping calibration/test time windows"):
        evaluate_conformal_calibration(bad_dataset)

    test_max_day = max(s.valuation_day for s in dataset.test_samples)
    shift_sample = dataset.shifted_samples[0]
    shifted_days = tuple(test_max_day - obs.age_days for obs in shift_sample.request.observations)
    overlapping_shift = replace(
        shift_sample,
        valuation_day=test_max_day,
        observation_days=shifted_days,
    )
    bad_shift_dataset = replace(
        dataset,
        shifted_samples=(overlapping_shift,) + dataset.shifted_samples[1:],
    )

    with pytest.raises(ValueError, match="Overlapping evaluation/shifted-test time windows"):
        evaluate_conformal_calibration(bad_shift_dataset)


def test_evaluate_conformal_calibration_rejects_mismatched_observation_days_and_future_obs():
    dataset = generate_synthetic_evaluation_dataset(
        SyntheticMarketConfig(seed=13, calibration_targets=25, test_targets=25, shifted_targets=10)
    )
    target_sample = dataset.test_samples[0]
    mismatched_sample = replace(
        target_sample,
        observation_days=target_sample.observation_days[:-1],
    )
    mismatched_dataset = replace(
        dataset,
        test_samples=(mismatched_sample,) + dataset.test_samples[1:],
    )
    with pytest.raises(ValueError, match="Observation-day metadata length"):
        evaluate_conformal_calibration(mismatched_dataset)

    future_sample = replace(
        target_sample,
        observation_days=(target_sample.valuation_day + 1,) + target_sample.observation_days[1:],
    )
    future_dataset = replace(
        dataset,
        test_samples=(future_sample,) + dataset.test_samples[1:],
    )
    with pytest.raises(ValueError, match="Temporal/future observation leakage"):
        evaluate_conformal_calibration(future_dataset)


def test_default_calibration_evaluation_produces_complete_metrics():
    report = run_default_calibration_evaluation(alpha=0.10, seed=2026)
    assert report.is_calibrated is True
    assert report.leakage_checks_passed is True
    assert len(report.verified_leakage_checks) == 6
    assert report.calibration_abstained_count >= 1

    base = report.baseline_metrics
    assert base.evaluation_sample_size == 120
    assert base.abstention_count >= 1
    assert base.evaluated_non_abstained_count < base.evaluation_sample_size
    assert base.conformal_coverage_non_abstained is not None
    assert base.conformal_coverage_non_abstained >= 0.85
    assert base.bootstrap_coverage_non_abstained is not None
    assert base.conformal_coverage_non_abstained > base.bootstrap_coverage_non_abstained
    assert base.yield_mae_bps is not None and base.yield_rmse_bps is not None
    assert base.price_mae is not None and base.price_rmse is not None
    assert len(base.coverage_by_maturity_bucket) == 3
    assert len(base.coverage_by_liquidity_bucket) == 3
    assert len(report.calibration_table) == 4
    assert report.shifted_regime_metrics is not None
    assert report.shifted_regime_metrics.conformal_coverage_non_abstained is not None


def test_calibration_evaluation_is_deterministic():
    first = run_default_calibration_evaluation(alpha=0.10, seed=2026)
    second = run_default_calibration_evaluation(alpha=0.10, seed=2026)
    assert first == second


def test_nonconformity_scores_reject_negative_and_non_finite_values():
    with pytest.raises(ValueError):
        fit_split_conformal_calibrator([-0.01])
    with pytest.raises(ValueError):
        fit_split_conformal_calibrator([float("nan")])
    with pytest.raises(ValueError):
        fit_split_conformal_calibrator([True])
