from pathlib import Path

from valora.main import build_nse_report


def test_default_report_uses_real_nse_snapshot():
    report = build_nse_report()

    assert report["data_source"]["name"] == "NSE Corporate Bonds Traded on Exchange"
    assert report["data_source"]["record_count"] == 106
    assert report["target"]["isin"] == "INE556F08LA4"
    assert report["target"]["observed_weighted_average_price"] == 96.8688
    assert report["target"]["observed_weighted_average_yield_pct"] == 8.41


def test_report_does_not_invent_transaction_level_uncertainty():
    report = build_nse_report()

    assert report["comparable_estimate"]["comparable_security_count"] == 2
    assert report["comparable_estimate"]["status"] == "LOW_EVIDENCE"
    assert report["comparable_estimate"]["interval"] is None
    assert "not a confidence interval" in (
        report["comparable_estimate"]["interval_note"].lower()
    )


def test_report_preserves_comparable_trade_counts_as_metadata():
    report = build_nse_report()

    comparables = report["selected_comparables"]
    assert {item["isin"] for item in comparables} == {
        "INE556F08LG1",
        "INE556F08KR0",
    }
    assert sum(item["reported_trade_count"] for item in comparables) == 9
    assert report["comparable_estimate"]["comparable_security_count"] == 2


def test_report_records_snapshot_fingerprint():
    report = build_nse_report()

    assert len(report["data_source"]["sha256"]) == 64
    assert report["data_source"]["retrieved_on"]
