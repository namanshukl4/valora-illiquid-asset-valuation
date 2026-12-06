from pathlib import Path

import pytest

from valora.comparables.nse_selection import select_nse_comparables
from valora.data.nse_csv import load_nse_snapshot
from valora.inference.nse_yield import estimate_nse_comparable_yield


DATA_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "raw"
    / "nse_corporate_bond_trades.csv"
)

TARGET_ISIN = "INE556F08LA4"

ISSUER_KEYS = {
    "INE556F08LA4": "SIDBI",
    "INE556F08LG1": "SIDBI",
    "INE556F08KR0": "SIDBI",
}


@pytest.fixture
def selection():
    snapshot = load_nse_snapshot(DATA_PATH)
    return select_nse_comparables(snapshot, TARGET_ISIN, ISSUER_KEYS)


def test_estimates_weighted_comparable_yield(selection):
    result = estimate_nse_comparable_yield(selection)

    assert result.target_isin == TARGET_ISIN
    assert result.observed_target_yield_pct == pytest.approx(8.41)
    assert result.comparable_yield_pct == pytest.approx(8.3999, abs=0.0002)
    assert result.comparable_yield_min_pct == pytest.approx(8.3998)
    assert result.comparable_yield_max_pct == pytest.approx(8.4)
    assert result.difference_from_target_bps < 0


def test_reports_low_evidence_for_two_comparable_securities(selection):
    result = estimate_nse_comparable_yield(selection)

    assert result.comparable_count == 2
    assert result.status == "LOW_EVIDENCE"


def test_effective_sample_size_is_bounded_by_comparable_count(selection):
    result = estimate_nse_comparable_yield(selection)

    assert 1.0 <= result.effective_sample_size <= result.comparable_count


def test_preserves_snapshot_hash(selection):
    result = estimate_nse_comparable_yield(selection)

    assert result.snapshot_sha256 == selection.snapshot_sha256


def test_rejects_zero_minimum_comparables(selection):
    with pytest.raises(ValueError, match="positive integer"):
        estimate_nse_comparable_yield(selection, minimum_comparables=0)


def test_rejects_non_integer_minimum_comparables(selection):
    with pytest.raises(ValueError, match="positive integer"):
        estimate_nse_comparable_yield(selection, minimum_comparables=2.5)


def test_returns_no_evidence_when_selection_has_no_comparables(selection):
    from dataclasses import replace

    empty_selection = replace(selection, selected=())

    result = estimate_nse_comparable_yield(empty_selection)

    assert result.status == "NO_EVIDENCE"
    assert result.comparable_count == 0
    assert result.effective_sample_size == 0.0
    assert result.comparable_yield_pct is None
    assert result.comparable_yield_min_pct is None
    assert result.comparable_yield_max_pct is None
    assert result.difference_from_target_bps is None
