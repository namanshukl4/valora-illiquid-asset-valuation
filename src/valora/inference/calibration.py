"""Split conformal residual calibration and out-of-sample empirical evaluation.

Split conformal calibration computes the quantile rank
k = ceil((n + 1) * (1 - alpha)) on non-abstained calibration absolute yield
residuals s_i = |y_i - hat_y_i|.

Important statistical caveats:
- A formal finite-sample marginal coverage guarantee (>= 1 - alpha) holds only
  under strict exchangeability between i.i.d. calibration and test pairs.
- In the bundled synthetic evaluation dataset, multiple targets within a
  partition share a finite pool of synthetic issuer profiles and comparable
  pools, creating within-issuer dependence rather than strict exchangeability.
  Accordingly, synthetic benchmark results are empirical out-of-sample checks,
  not a formal finite-sample guarantee or evidence of real-market coverage.
- Ordinary split conformal prediction does NOT guarantee conditional coverage
  within maturity buckets, issuer groups, or liquidity regimes.
- Weighted bootstrap intervals measure empirical resampling dispersion and are
  kept explicitly separate from split conformal prediction intervals.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite, sqrt
from statistics import mean, median

from valora.core.models import Bond
from valora.core.outcomes import ValuationOutcome
from valora.data.evaluation import (
    SyntheticEvaluationDataset,
    SyntheticEvaluationSample,
    SyntheticMarketConfig,
    generate_synthetic_evaluation_dataset,
)
from valora.pricing.discounting import price_bond
from valora.pricing.engine import ValuationEngineConfig, value_bond


@dataclass(frozen=True)
class SplitConformalConfig:
    """Configuration for finite-sample split conformal yield calibration."""

    alpha: float = 0.10
    min_calibration_samples: int = 20
    min_discount_yield: float = -0.98

    def __post_init__(self) -> None:
        if (
            isinstance(self.alpha, bool)
            or not isfinite(self.alpha)
            or not 0.0 < self.alpha < 1.0
        ):
            raise ValueError("alpha must be finite and strictly between 0 and 1")
        if (
            isinstance(self.min_calibration_samples, bool)
            or not isinstance(self.min_calibration_samples, int)
            or self.min_calibration_samples < 1
        ):
            raise ValueError("min_calibration_samples must be a positive integer")
        if (
            isinstance(self.min_discount_yield, bool)
            or not isfinite(self.min_discount_yield)
            or self.min_discount_yield <= -1.0
            or self.min_discount_yield >= 0.0
        ):
            raise ValueError("min_discount_yield must be in (-1.0, 0.0)")


@dataclass(frozen=True)
class SplitConformalCalibrator:
    """Fitted split conformal calibrator with explicit finite-sample metadata."""

    alpha: float
    nominal_coverage: float
    calibration_sample_size: int
    abstained_calibration_count: int
    quantile_rank: int
    nonconformity_radius: float | None
    is_calibrated: bool
    calibration_scores: tuple[float, ...]
    coverage_guarantee_note: str
    insufficiency_reason: str | None = None


@dataclass(frozen=True)
class CalibratedPredictionInterval:
    """Split conformal prediction interval with explicit semantic separation."""

    nominal_coverage: float
    nonconformity_radius: float
    lower_yield: float
    upper_yield: float
    lower_price: float
    upper_price: float
    calibration_sample_size: int


@dataclass(frozen=True)
class CalibratedValuationOutcome:
    """Combined valuation output keeping point, bootstrap, conformal, and heuristic distinct."""

    security_id: str
    evidence_status: str
    indicative_point_yield: float | None
    indicative_fair_value: float | None
    bootstrap_dispersion_yield_interval: tuple[float, float] | None
    bootstrap_dispersion_price_interval: tuple[float, float] | None
    calibrated_prediction_interval: CalibratedPredictionInterval | None
    reliability_heuristic_score: float
    is_calibrated: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class BucketCoverageMetrics:
    """Stratified point accuracy and interval coverage for a slice."""

    bucket: str
    total_count: int
    non_abstained_count: int
    abstention_count: int
    conformal_coverage_non_abstained: float | None
    bootstrap_coverage_non_abstained: float | None
    mean_conformal_yield_width_bps: float | None
    yield_mae_bps: float | None
    yield_rmse_bps: float | None


@dataclass(frozen=True)
class CalibrationTableRow:
    """Empirical coverage comparison at one nominal coverage level."""

    nominal_coverage: float
    alpha: float
    is_calibrated: bool
    nonconformity_radius_bps: float | None
    empirical_coverage_non_abstained: float | None
    mean_yield_width_bps: float | None
    median_yield_width_bps: float | None
    evaluated_count: int


@dataclass(frozen=True)
class RegimeEvaluationMetrics:
    """Evaluation summary for one held-out partition."""

    partition_name: str
    regime_name: str
    evaluation_sample_size: int
    evaluated_non_abstained_count: int
    abstention_count: int
    nominal_coverage: float
    conformal_coverage_overall: float
    conformal_coverage_non_abstained: float | None
    bootstrap_coverage_non_abstained: float | None
    conformal_mean_yield_width_bps: float | None
    conformal_median_yield_width_bps: float | None
    conformal_mean_price_width: float | None
    conformal_median_price_width: float | None
    bootstrap_mean_yield_width_bps: float | None
    bootstrap_median_yield_width_bps: float | None
    yield_mae_bps: float | None
    yield_rmse_bps: float | None
    price_mae: float | None
    price_rmse: float | None
    coverage_by_maturity_bucket: tuple[BucketCoverageMetrics, ...]
    coverage_by_liquidity_bucket: tuple[BucketCoverageMetrics, ...]
    coverage_by_evidence_status: tuple[BucketCoverageMetrics, ...]


@dataclass(frozen=True)
class CalibrationEvaluationReport:
    """Complete out-of-sample calibration and evaluation report."""

    nominal_coverage: float
    calibration_total_targets: int
    calibration_sample_size: int
    calibration_abstained_count: int
    conformal_radius_bps: float | None
    is_calibrated: bool
    baseline_metrics: RegimeEvaluationMetrics
    shifted_regime_metrics: RegimeEvaluationMetrics | None
    calibration_table: tuple[CalibrationTableRow, ...]
    leakage_checks_passed: bool
    verified_leakage_checks: tuple[str, ...]
    limitations: tuple[str, ...]


def fit_split_conformal_calibrator(
    nonconformity_scores: tuple[float, ...] | list[float],
    config: SplitConformalConfig | None = None,
    *,
    abstained_calibration_count: int = 0,
) -> SplitConformalCalibrator:
    """Fit a split conformal calibrator from non-abstained calibration residuals.

    The finite-sample conformal rank is ceil((n + 1) * (1 - alpha)). When
    rank > n or n < config.min_calibration_samples, the calibrator refuses to
    claim calibrated coverage and sets is_calibrated=False.
    """
    config = config or SplitConformalConfig()
    if (
        isinstance(abstained_calibration_count, bool)
        or not isinstance(abstained_calibration_count, int)
        or abstained_calibration_count < 0
    ):
        raise ValueError("abstained_calibration_count must be a non-negative integer")

    cleaned: list[float] = []
    for score in nonconformity_scores:
        if isinstance(score, bool) or not isfinite(score) or score < 0.0:
            raise ValueError("All nonconformity scores must be finite and non-negative")
        cleaned.append(float(score))

    cleaned.sort()
    n = len(cleaned)
    nominal_coverage = 1.0 - config.alpha
    quantile_rank = ceil((n + 1) * nominal_coverage) if n > 0 else 1

    note = (
        f"Split conformal residual quantile at nominal coverage {nominal_coverage:.1%}. "
        "Formal marginal coverage >= 1 - alpha requires strict exchangeability across "
        "calibration and test pairs; clustered issuer profiles or regime shifts violate "
        "exchangeability, and conditional subgroup coverage is not guaranteed."
    )

    if n == 0:
        return SplitConformalCalibrator(
            alpha=config.alpha,
            nominal_coverage=nominal_coverage,
            calibration_sample_size=0,
            abstained_calibration_count=abstained_calibration_count,
            quantile_rank=quantile_rank,
            nonconformity_radius=None,
            is_calibrated=False,
            calibration_scores=(),
            coverage_guarantee_note=note,
            insufficiency_reason="No non-abstained calibration observations available.",
        )

    if n < config.min_calibration_samples or quantile_rank > n:
        return SplitConformalCalibrator(
            alpha=config.alpha,
            nominal_coverage=nominal_coverage,
            calibration_sample_size=n,
            abstained_calibration_count=abstained_calibration_count,
            quantile_rank=quantile_rank,
            nonconformity_radius=None,
            is_calibrated=False,
            calibration_scores=tuple(cleaned),
            coverage_guarantee_note=note,
            insufficiency_reason=(
                f"Calibration sample size n={n} is insufficient for finite-sample "
                f"quantile rank k={quantile_rank} and minimum {config.min_calibration_samples}."
            ),
        )

    radius = cleaned[quantile_rank - 1]
    return SplitConformalCalibrator(
        alpha=config.alpha,
        nominal_coverage=nominal_coverage,
        calibration_sample_size=n,
        abstained_calibration_count=abstained_calibration_count,
        quantile_rank=quantile_rank,
        nonconformity_radius=radius,
        is_calibrated=True,
        calibration_scores=tuple(cleaned),
        coverage_guarantee_note=note,
        insufficiency_reason=None,
    )


def apply_conformal_calibration(
    outcome: ValuationOutcome,
    bond: Bond,
    calibrator: SplitConformalCalibrator,
    *,
    min_discount_yield: float = -0.98,
) -> CalibratedValuationOutcome:
    """Attach a calibrated conformal interval to a ValuationOutcome without overwriting bootstrap."""
    if outcome.status == "ABSTAINED" or outcome.valuation is None:
        return CalibratedValuationOutcome(
            security_id=bond.security_id,
            evidence_status=outcome.status,
            indicative_point_yield=None,
            indicative_fair_value=None,
            bootstrap_dispersion_yield_interval=None,
            bootstrap_dispersion_price_interval=None,
            calibrated_prediction_interval=None,
            reliability_heuristic_score=outcome.reliability_score,
            is_calibrated=False,
            reasons=outcome.reasons,
        )

    valuation = outcome.valuation
    bootstrap_price_interval = (valuation.lower_bound, valuation.upper_bound)

    if not calibrator.is_calibrated or calibrator.nonconformity_radius is None:
        reasons = tuple(outcome.reasons) + (
            calibrator.insufficiency_reason
            or "Split conformal calibrator is uncalibrated; no calibrated prediction interval emitted.",
        )
        return CalibratedValuationOutcome(
            security_id=bond.security_id,
            evidence_status=outcome.status,
            indicative_point_yield=valuation.estimated_yield,
            indicative_fair_value=valuation.fair_value,
            bootstrap_dispersion_yield_interval=None,
            bootstrap_dispersion_price_interval=bootstrap_price_interval,
            calibrated_prediction_interval=None,
            reliability_heuristic_score=outcome.reliability_score,
            is_calibrated=False,
            reasons=reasons,
        )

    radius = calibrator.nonconformity_radius
    lower_yield = max(min_discount_yield, valuation.estimated_yield - radius)
    upper_yield = valuation.estimated_yield + radius
    lower_price = price_bond(bond, upper_yield)
    upper_price = price_bond(bond, lower_yield)

    interval = CalibratedPredictionInterval(
        nominal_coverage=calibrator.nominal_coverage,
        nonconformity_radius=radius,
        lower_yield=lower_yield,
        upper_yield=upper_yield,
        lower_price=lower_price,
        upper_price=upper_price,
        calibration_sample_size=calibrator.calibration_sample_size,
    )
    reasons = tuple(outcome.reasons) + (calibrator.coverage_guarantee_note,)

    return CalibratedValuationOutcome(
        security_id=bond.security_id,
        evidence_status=outcome.status,
        indicative_point_yield=valuation.estimated_yield,
        indicative_fair_value=valuation.fair_value,
        bootstrap_dispersion_yield_interval=None,
        bootstrap_dispersion_price_interval=bootstrap_price_interval,
        calibrated_prediction_interval=interval,
        reliability_heuristic_score=outcome.reliability_score,
        is_calibrated=True,
        reasons=reasons,
    )


@dataclass(frozen=True)
class _EvaluatedSampleRecord:
    sample: SyntheticEvaluationSample
    outcome: ValuationOutcome
    bootstrap_covered: bool | None
    bootstrap_yield_width: float | None
    conformal_covered: bool | None
    conformal_yield_width: float | None
    conformal_price_width: float | None
    yield_error: float | None
    price_error: float | None


def _verify_sample_leakage_guards(
    sample: SyntheticEvaluationSample,
    *,
    allowed_issuers: set[str],
    forbidden_issuers: set[str],
    checks: dict[str, bool],
) -> None:
    sample_issuer = sample.issuer_group.strip().casefold()
    bond_issuer = sample.request.bond.issuer.strip().casefold()

    if sample_issuer not in allowed_issuers or sample_issuer in forbidden_issuers:
        checks["pairwise_disjoint_issuer_groups"] = False
        raise ValueError(
            f"Issuer leakage detected for {sample.sample_id}: {sample.issuer_group}"
        )
    if bond_issuer != sample_issuer:
        checks["permitted_partition_comparable_issuers"] = False
        raise ValueError(
            f"Target bond issuer {sample.request.bond.issuer!r} does not match "
            f"partition issuer_group {sample.issuer_group!r} in {sample.sample_id}"
        )

    if len(sample.observation_days) != len(sample.request.observations):
        checks["observation_day_metadata_lengths"] = False
        raise ValueError(
            f"Observation-day metadata length ({len(sample.observation_days)}) does not "
            f"match observation count ({len(sample.request.observations)}) in {sample.sample_id}"
        )

    target_id = sample.request.bond.security_id.strip().casefold()
    for obs, obs_day in zip(sample.request.observations, sample.observation_days):
        if obs.security_id.strip().casefold() == target_id:
            checks["no_target_self_comparison"] = False
            raise ValueError(f"Target self-comparison detected in {sample.sample_id}")

        obs_issuer = obs.issuer.strip().casefold()
        if obs_issuer not in allowed_issuers or obs_issuer in forbidden_issuers:
            checks["permitted_partition_comparable_issuers"] = False
            raise ValueError(
                f"Forbidden comparable issuer {obs.issuer!r} in {sample.sample_id} "
                f"(partition={sample.partition})"
            )

        if (
            obs_day > sample.valuation_day
            or obs.age_days < 0
            or (sample.valuation_day - obs_day) != obs.age_days
        ):
            checks["no_future_observations"] = False
            raise ValueError(
                f"Temporal/future observation leakage detected in {sample.sample_id}: "
                f"obs_day={obs_day}, valuation_day={sample.valuation_day}, age_days={obs.age_days}"
            )


def verify_dataset_leakage_guards(dataset: SyntheticEvaluationDataset) -> dict[str, bool]:
    """Validate pairwise issuer disjointness, time-window separation, and sample guards."""
    if not dataset.calibration_samples or not dataset.test_samples:
        raise ValueError("Calibration and test partitions must both be non-empty")

    checks = {
        "pairwise_disjoint_issuer_groups": True,
        "partition_time_window_separation": True,
        "observation_day_metadata_lengths": True,
        "permitted_partition_comparable_issuers": True,
        "no_future_observations": True,
        "no_target_self_comparison": True,
    }

    cal_issuers = {s.issuer_group.strip().casefold() for s in dataset.calibration_samples}
    test_issuers = {s.issuer_group.strip().casefold() for s in dataset.test_samples}
    shift_issuers = {s.issuer_group.strip().casefold() for s in dataset.shifted_samples}

    if (
        (cal_issuers & test_issuers)
        or (cal_issuers & shift_issuers)
        or (test_issuers & shift_issuers)
    ):
        checks["pairwise_disjoint_issuer_groups"] = False
        raise ValueError(
            "Calibration, baseline-test, and shifted-test partitions must have "
            "pairwise disjoint issuer groups"
        )

    cal_days = [s.valuation_day for s in dataset.calibration_samples]
    test_days = [s.valuation_day for s in dataset.test_samples]
    if max(cal_days) >= min(test_days):
        checks["partition_time_window_separation"] = False
        raise ValueError(
            f"Overlapping calibration/test time windows: max_cal_day={max(cal_days)} "
            f">= min_test_day={min(test_days)}"
        )

    if dataset.shifted_samples:
        shift_days = [s.valuation_day for s in dataset.shifted_samples]
        if max(test_days) >= min(shift_days) or max(cal_days) >= min(shift_days):
            checks["partition_time_window_separation"] = False
            raise ValueError(
                f"Overlapping evaluation/shifted-test time windows: "
                f"max_test_day={max(test_days)}, min_shift_day={min(shift_days)}"
            )

    for sample in dataset.calibration_samples:
        _verify_sample_leakage_guards(
            sample,
            allowed_issuers=cal_issuers,
            forbidden_issuers=test_issuers | shift_issuers,
            checks=checks,
        )
    for sample in dataset.test_samples:
        _verify_sample_leakage_guards(
            sample,
            allowed_issuers=test_issuers,
            forbidden_issuers=cal_issuers | shift_issuers,
            checks=checks,
        )
    for sample in dataset.shifted_samples:
        _verify_sample_leakage_guards(
            sample,
            allowed_issuers=shift_issuers,
            forbidden_issuers=cal_issuers | test_issuers,
            checks=checks,
        )

    return checks


def _aggregate_bucket(
    bucket_name: str,
    records: list[_EvaluatedSampleRecord],
) -> BucketCoverageMetrics:
    total = len(records)
    non_abstained = [r for r in records if r.outcome.status != "ABSTAINED"]
    abstentions = total - len(non_abstained)
    if not non_abstained:
        return BucketCoverageMetrics(
            bucket=bucket_name,
            total_count=total,
            non_abstained_count=0,
            abstention_count=abstentions,
            conformal_coverage_non_abstained=None,
            bootstrap_coverage_non_abstained=None,
            mean_conformal_yield_width_bps=None,
            yield_mae_bps=None,
            yield_rmse_bps=None,
        )

    conformal_flags = [r.conformal_covered for r in non_abstained if r.conformal_covered is not None]
    bootstrap_flags = [r.bootstrap_covered for r in non_abstained if r.bootstrap_covered is not None]
    conformal_widths = [
        r.conformal_yield_width * 10_000.0
        for r in non_abstained
        if r.conformal_yield_width is not None
    ]
    y_errors = [r.yield_error * 10_000.0 for r in non_abstained if r.yield_error is not None]

    return BucketCoverageMetrics(
        bucket=bucket_name,
        total_count=total,
        non_abstained_count=len(non_abstained),
        abstention_count=abstentions,
        conformal_coverage_non_abstained=(
            sum(conformal_flags) / len(conformal_flags) if conformal_flags else None
        ),
        bootstrap_coverage_non_abstained=(
            sum(bootstrap_flags) / len(bootstrap_flags) if bootstrap_flags else None
        ),
        mean_conformal_yield_width_bps=(mean(conformal_widths) if conformal_widths else None),
        yield_mae_bps=(mean(abs(err) for err in y_errors) if y_errors else None),
        yield_rmse_bps=(sqrt(mean(err * err for err in y_errors)) if y_errors else None),
    )


def _evaluate_partition(
    *,
    partition_name: str,
    regime_name: str,
    samples: tuple[SyntheticEvaluationSample, ...],
    calibrator: SplitConformalCalibrator,
    engine_config: ValuationEngineConfig,
    precomputed_outcomes: dict[str, ValuationOutcome] | None = None,
) -> RegimeEvaluationMetrics:
    records: list[_EvaluatedSampleRecord] = []

    for sample in samples:
        outcome = (
            precomputed_outcomes[sample.sample_id]
            if precomputed_outcomes is not None
            else value_bond(sample.request, engine_config)
        )
        if outcome.status == "ABSTAINED" or outcome.valuation is None:
            records.append(
                _EvaluatedSampleRecord(
                    sample=sample,
                    outcome=outcome,
                    bootstrap_covered=None,
                    bootstrap_yield_width=None,
                    conformal_covered=None,
                    conformal_yield_width=None,
                    conformal_price_width=None,
                    yield_error=None,
                    price_error=None,
                )
            )
            continue

        val = outcome.valuation
        true_yield = sample.true_yield
        true_price = price_bond(sample.request.bond, true_yield)

        # Bootstrap coverage on price interval (equivalent monotonically to yield interval).
        bootstrap_covered = val.lower_bound <= true_price <= val.upper_bound
        # Recover implied yield width from engine's yield bounds via bootstrap or price bounds:
        # We compute yield bounds directly using lower/upper price or exact yield dispersion:
        # Note: ValuationResult stores price bounds; let's also recover yield interval width
        # accurately by running/checking monotonicity or using yield_error:
        # Better yet, compute exact bootstrap yield bounds via engine internals?
        # No, price_bond is monotonic, and for width we can record price width and invert or
        # call estimate_yield_with_uncertainty? Calling price check is exact for coverage!
        # Let's invert or estimate yield width cleanly via finite difference or bisect?
        # Wait: bisecting price_bond is 20 iterations -> exact to 1e-10! Even cleaner, we know
        # price_bond(bond, y) is strictly decreasing. Let's compute exact implied yield bounds
        # with a tiny 40-step bisection helper so we never duplicate bootstrap RNG calls!
        boot_low_y = _invert_price_to_yield(sample.request.bond, val.upper_bound)
        boot_high_y = _invert_price_to_yield(sample.request.bond, val.lower_bound)
        bootstrap_yield_width = max(0.0, boot_high_y - boot_low_y)

        calibrated = apply_conformal_calibration(outcome, sample.request.bond, calibrator)
        if calibrated.calibrated_prediction_interval is not None:
            interval = calibrated.calibrated_prediction_interval
            conformal_covered = interval.lower_yield <= true_yield <= interval.upper_yield
            conformal_yield_width = interval.upper_yield - interval.lower_yield
            conformal_price_width = interval.upper_price - interval.lower_price
        else:
            conformal_covered = None
            conformal_yield_width = None
            conformal_price_width = None

        records.append(
            _EvaluatedSampleRecord(
                sample=sample,
                outcome=outcome,
                bootstrap_covered=bootstrap_covered,
                bootstrap_yield_width=bootstrap_yield_width,
                conformal_covered=conformal_covered,
                conformal_yield_width=conformal_yield_width,
                conformal_price_width=conformal_price_width,
                yield_error=val.estimated_yield - true_yield,
                price_error=val.fair_value - true_price,
            )
        )

    total = len(records)
    non_abstained = [r for r in records if r.outcome.status != "ABSTAINED"]
    abstentions = total - len(non_abstained)

    conformal_flags = [r.conformal_covered for r in non_abstained if r.conformal_covered is not None]
    bootstrap_flags = [r.bootstrap_covered for r in non_abstained if r.bootstrap_covered is not None]
    conf_y_widths = [
        r.conformal_yield_width * 10_000.0
        for r in non_abstained
        if r.conformal_yield_width is not None
    ]
    conf_p_widths = [
        r.conformal_price_width
        for r in non_abstained
        if r.conformal_price_width is not None
    ]
    boot_y_widths = [
        r.bootstrap_yield_width * 10_000.0
        for r in non_abstained
        if r.bootstrap_yield_width is not None
    ]
    y_errors = [r.yield_error * 10_000.0 for r in non_abstained if r.yield_error is not None]
    p_errors = [r.price_error for r in non_abstained if r.price_error is not None]

    # Overall coverage treats abstentions conservatively as not covered.
    conformal_covered_total = sum(1 for flag in conformal_flags if flag)
    conformal_coverage_overall = conformal_covered_total / total if total > 0 else 0.0

    maturity_buckets = tuple(
        _aggregate_bucket(label, [r for r in records if r.sample.maturity_bucket == label])
        for label in ("short_1_3y", "medium_4_7y", "long_8_15y")
    )
    liquidity_buckets = tuple(
        _aggregate_bucket(label, [r for r in records if r.sample.liquidity_bucket == label])
        for label in ("high", "medium", "low")
    )
    status_buckets = tuple(
        _aggregate_bucket(status, [r for r in records if r.outcome.status == status])
        for status in ("VALUED", "LOW_EVIDENCE", "ABSTAINED")
    )

    return RegimeEvaluationMetrics(
        partition_name=partition_name,
        regime_name=regime_name,
        evaluation_sample_size=total,
        evaluated_non_abstained_count=len(non_abstained),
        abstention_count=abstentions,
        nominal_coverage=calibrator.nominal_coverage,
        conformal_coverage_overall=conformal_coverage_overall,
        conformal_coverage_non_abstained=(
            sum(conformal_flags) / len(conformal_flags) if conformal_flags else None
        ),
        bootstrap_coverage_non_abstained=(
            sum(bootstrap_flags) / len(bootstrap_flags) if bootstrap_flags else None
        ),
        conformal_mean_yield_width_bps=(mean(conf_y_widths) if conf_y_widths else None),
        conformal_median_yield_width_bps=(median(conf_y_widths) if conf_y_widths else None),
        conformal_mean_price_width=(mean(conf_p_widths) if conf_p_widths else None),
        conformal_median_price_width=(median(conf_p_widths) if conf_p_widths else None),
        bootstrap_mean_yield_width_bps=(mean(boot_y_widths) if boot_y_widths else None),
        bootstrap_median_yield_width_bps=(median(boot_y_widths) if boot_y_widths else None),
        yield_mae_bps=(mean(abs(err) for err in y_errors) if y_errors else None),
        yield_rmse_bps=(sqrt(mean(err * err for err in y_errors)) if y_errors else None),
        price_mae=(mean(abs(err) for err in p_errors) if p_errors else None),
        price_rmse=(sqrt(mean(err * err for err in p_errors)) if p_errors else None),
        coverage_by_maturity_bucket=maturity_buckets,
        coverage_by_liquidity_bucket=liquidity_buckets,
        coverage_by_evidence_status=status_buckets,
    )


def _invert_price_to_yield(bond: Bond, target_price: float) -> float:
    """Invert strictly monotone annual-pay bullet bond price back to annual yield."""
    low, high = -0.95, 4.5
    for _ in range(48):
        mid = 0.5 * (low + high)
        if price_bond(bond, mid) > target_price:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def evaluate_conformal_calibration(
    dataset: SyntheticEvaluationDataset,
    *,
    conformal_config: SplitConformalConfig | None = None,
    engine_config: ValuationEngineConfig | None = None,
    calibration_levels: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95),
) -> CalibrationEvaluationReport:
    """Run leak-free split conformal calibration and out-of-sample evaluation."""
    conformal_config = conformal_config or SplitConformalConfig()
    engine_config = engine_config or ValuationEngineConfig()

    leakage_checks = verify_dataset_leakage_guards(dataset)
    leakage_checks_passed = bool(leakage_checks) and all(leakage_checks.values())
    if not leakage_checks_passed:
        raise ValueError(f"Leakage checks failed: {leakage_checks}")

    # Fit nonconformity scores strictly on the calibration partition.
    calibration_scores: list[float] = []
    calibration_abstained = 0
    for sample in dataset.calibration_samples:
        outcome = value_bond(sample.request, engine_config)
        if outcome.status == "ABSTAINED" or outcome.valuation is None:
            calibration_abstained += 1
            continue
        residual = abs(sample.true_yield - outcome.valuation.estimated_yield)
        calibration_scores.append(residual)

    calibrator = fit_split_conformal_calibrator(
        calibration_scores,
        conformal_config,
        abstained_calibration_count=calibration_abstained,
    )

    # Precompute test outcomes once so multi-alpha table evaluation reuses deterministic outputs.
    test_outcomes = {
        sample.sample_id: value_bond(sample.request, engine_config)
        for sample in dataset.test_samples
    }

    baseline_metrics = _evaluate_partition(
        partition_name="held_out_test",
        regime_name="baseline",
        samples=dataset.test_samples,
        calibrator=calibrator,
        engine_config=engine_config,
        precomputed_outcomes=test_outcomes,
    )

    shifted_metrics = (
        _evaluate_partition(
            partition_name="shifted_regime_test",
            regime_name="stressed_shift",
            samples=dataset.shifted_samples,
            calibrator=calibrator,
            engine_config=engine_config,
        )
        if dataset.shifted_samples
        else None
    )

    table_rows: list[CalibrationTableRow] = []
    for level in calibration_levels:
        alpha = round(1.0 - level, 6)
        level_config = SplitConformalConfig(
            alpha=alpha,
            min_calibration_samples=conformal_config.min_calibration_samples,
            min_discount_yield=conformal_config.min_discount_yield,
        )
        level_calibrator = fit_split_conformal_calibrator(
            calibration_scores,
            level_config,
            abstained_calibration_count=calibration_abstained,
        )
        level_metrics = _evaluate_partition(
            partition_name="held_out_test",
            regime_name="baseline",
            samples=dataset.test_samples,
            calibrator=level_calibrator,
            engine_config=engine_config,
            precomputed_outcomes=test_outcomes,
        )
        table_rows.append(
            CalibrationTableRow(
                nominal_coverage=level,
                alpha=alpha,
                is_calibrated=level_calibrator.is_calibrated,
                nonconformity_radius_bps=(
                    level_calibrator.nonconformity_radius * 10_000.0
                    if level_calibrator.nonconformity_radius is not None
                    else None
                ),
                empirical_coverage_non_abstained=level_metrics.conformal_coverage_non_abstained,
                mean_yield_width_bps=level_metrics.conformal_mean_yield_width_bps,
                median_yield_width_bps=level_metrics.conformal_median_yield_width_bps,
                evaluated_count=level_metrics.evaluated_non_abstained_count,
            )
        )

    return CalibrationEvaluationReport(
        nominal_coverage=calibrator.nominal_coverage,
        calibration_total_targets=len(dataset.calibration_samples),
        calibration_sample_size=calibrator.calibration_sample_size,
        calibration_abstained_count=calibrator.abstained_calibration_count,
        conformal_radius_bps=(
            calibrator.nonconformity_radius * 10_000.0
            if calibrator.nonconformity_radius is not None
            else None
        ),
        is_calibrated=calibrator.is_calibrated,
        baseline_metrics=baseline_metrics,
        shifted_regime_metrics=shifted_metrics,
        calibration_table=tuple(table_rows),
        leakage_checks_passed=leakage_checks_passed,
        verified_leakage_checks=tuple(
            name for name, passed in leakage_checks.items() if passed
        ),
        limitations=dataset.limitations,
    )


def run_default_calibration_evaluation(
    *,
    alpha: float = 0.10,
    seed: int = 2026,
) -> CalibrationEvaluationReport:
    """Run the deterministic synthetic split-conformal calibration benchmark."""
    dataset = generate_synthetic_evaluation_dataset(
        SyntheticMarketConfig(seed=seed)
    )
    return evaluate_conformal_calibration(
        dataset,
        conformal_config=SplitConformalConfig(alpha=alpha),
    )
