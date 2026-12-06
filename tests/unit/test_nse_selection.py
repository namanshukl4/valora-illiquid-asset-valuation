from dataclasses import replace
from pathlib import Path

import pytest

from valora.comparables.nse_selection import (
    NSESelectionConfig,
    select_nse_comparables,
)
from valora.data.nse_csv import load_nse_snapshot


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
def snapshot():
    return load_nse_snapshot(DATA_PATH)


def test_selects_only_explicitly_mapped_same_issuer_comparables(snapshot):
    result = select_nse_comparables(snapshot, TARGET_ISIN, ISSUER_KEYS)

    selected_isins = {item.record.isin for item in result.selected}
    assert selected_isins == {"INE556F08LG1", "INE556F08KR0"}
    assert result.target.isin == TARGET_ISIN
    assert TARGET_ISIN not in selected_isins
    assert result.issuer_key == "sidbi"


def test_selection_is_ranked_and_scores_are_bounded(snapshot):
    result = select_nse_comparables(snapshot, TARGET_ISIN, ISSUER_KEYS)

    scores = [item.similarity_score for item in result.selected]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < score <= 1.0 for score in scores)


def test_trade_count_is_not_used_to_change_similarity(snapshot):
    result = select_nse_comparables(snapshot, TARGET_ISIN, ISSUER_KEYS)
    original = {item.record.isin: item.similarity_score for item in result.selected}

    changed_records = tuple(
        replace(record, trade_count=9999)
        if record.isin == "INE556F08LG1"
        else record
        for record in snapshot.records
    )
    changed_snapshot = replace(snapshot, records=changed_records)
    changed = select_nse_comparables(changed_snapshot, TARGET_ISIN, ISSUER_KEYS)
    updated = {item.record.isin: item.similarity_score for item in changed.selected}

    assert updated == original


def test_requires_explicit_target_issuer_key(snapshot):
    with pytest.raises(ValueError, match="explicit issuer key"):
        select_nse_comparables(snapshot, TARGET_ISIN, {})


def test_rejects_unknown_isin_in_issuer_mapping(snapshot):
    mapping = {**ISSUER_KEYS, "NOT-A-REAL-ISIN": "SIDBI"}
    with pytest.raises(ValueError, match="unknown ISINs"):
        select_nse_comparables(snapshot, TARGET_ISIN, mapping)


def test_rejects_invalid_selection_configuration():
    with pytest.raises(ValueError, match="max_coupon_gap_pct"):
        NSESelectionConfig(max_coupon_gap_pct=float("nan"))


def test_missing_issuer_mapping_is_audited_as_rejection(snapshot):
    result = select_nse_comparables(snapshot, TARGET_ISIN, ISSUER_KEYS)
    rejected_isins = {item.isin for item in result.rejected}

    assert TARGET_ISIN not in rejected_isins
    assert "INE556F08LG1" not in rejected_isins
    assert "INE556F08KR0" not in rejected_isins
    assert len(result.rejected) > 0
    assert all(item.reason for item in result.rejected)



@pytest.mark.parametrize("value", [0, -1, 365.5, True])
def test_rejects_invalid_maturity_gap_days(value):
    with pytest.raises(ValueError, match="positive integer"):
        NSESelectionConfig(max_maturity_gap_days=value)

def test_normalizes_lowercase_isin_mapping_keys(snapshot):
    lowercase_mapping = {
        isin.lower(): issuer
        for isin, issuer in ISSUER_KEYS.items()
    }

    result = select_nse_comparables(
        snapshot,
        TARGET_ISIN.lower(),
        lowercase_mapping,
    )

    assert {item.record.isin for item in result.selected} == {
        "INE556F08LG1",
        "INE556F08KR0",
    }
