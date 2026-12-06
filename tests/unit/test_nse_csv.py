import csv
from datetime import date

import pytest

from valora.data.nse_csv import (
    load_nse_snapshot,
    parse_coupon_pct,
    parse_maturity_date,
)


HEADERS = [
    "ISIN \n",
    "DESCRIPTOR \n",
    "WEIGHTED AVERAGE PRICE \n",
    "LAST TRADE PRICE \n",
    "WEIGHTED  AVERAGE YIELD \n(YTM) (%)",
    "LAST  TRADE YIELD  \n(Annualized) (%)",
    "VALUE \n (? Crores)",
    "NO. OF TRADES \n",
]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(rows)


def valid_row(isin="INE556F08LA4", descriptor="SIDBI 6.74 BD 10JN29 FVRS1LAC"):
    return {
        HEADERS[0]: isin,
        HEADERS[1]: descriptor,
        HEADERS[2]: "97.1847",
        HEADERS[3]: "97.1836",
        HEADERS[4]: "8.4100",
        HEADERS[5]: "8.4000",
        HEADERS[6]: "550",
        HEADERS[7]: "7",
    }


def test_actual_nse_snapshot_loads_and_contains_target():
    snapshot_path = (
        __import__("pathlib").Path(__file__).resolve().parents[2]
        / "data" / "raw" / "nse_corporate_bond_trades.csv"
    )
    snapshot = load_nse_snapshot(snapshot_path)

    assert len(snapshot.records) == 106
    target = next(r for r in snapshot.records if r.isin == "INE556F08LA4")
    assert target.parsed_coupon_pct == pytest.approx(6.74)
    assert target.parsed_maturity_date == date(2029, 6, 10)
    assert target.weighted_average_yield_pct == pytest.approx(8.41)
    assert target.trade_count == 1
    assert sum(r.parsed_coupon_pct is not None for r in snapshot.records) == 105
    assert sum(r.parsed_maturity_date is not None for r in snapshot.records) == 105

    invalid_maturity = [
        r.isin for r in snapshot.records
        if r.parsed_maturity_date is None
    ]
    assert invalid_maturity == ["INE121A07RT7"]



def test_snapshot_records_provenance_and_stable_hash(tmp_path):
    path = tmp_path / "nse.csv"
    write_csv(path, [valid_row()])

    first = load_nse_snapshot(path, retrieved_on=date(2026, 12, 6))
    second = load_nse_snapshot(path, retrieved_on=date(2026, 12, 6))

    assert first.retrieved_on == date(2026, 12, 6)
    assert len(first.sha256) == 64
    assert first.sha256 == second.sha256
    assert first.source_url.startswith("https://www.nseindia.in/")


def test_coupon_parser_supports_ncd_bd_and_loa():
    assert parse_coupon_pct("ISSUER 7.95 NCD29JN28") == pytest.approx(7.95)
    assert parse_coupon_pct("ISSUER 8.58BD14FB29") == pytest.approx(8.58)
    assert parse_coupon_pct("ISSUER 6.75 LOA 26SP31") == pytest.approx(6.75)


def test_coupon_parser_does_not_invent_missing_coupon():
    assert parse_coupon_pct("ALPHAGREP SECURITIES PRIVATE LIMITED BR NCD 24MY30") is None


def test_maturity_parser_supports_month_aliases_and_loa_suffix():
    assert parse_maturity_date(
        "LIC HOUSING 7.95 NCD29JN28 FVRS10LACLOAUPTO27MY18"
    ) == date(2028, 6, 29)
    assert parse_maturity_date("EXPORT BANK 7.12 BD 27JU30 FVRS1LAC") == date(2030, 6, 27)


def test_maturity_parser_rejects_invalid_calendar_date():
    assert parse_maturity_date("CHOLA 8.50 NCD 31JN27 FVRS1000") is None


def test_loader_rejects_duplicate_isins(tmp_path):
    path = tmp_path / "duplicates.csv"
    write_csv(path, [valid_row(), valid_row()])

    with pytest.raises(ValueError, match="Duplicate ISIN"):
        load_nse_snapshot(path)


def test_loader_rejects_invalid_isin(tmp_path):
    path = tmp_path / "invalid_isin.csv"
    write_csv(path, [valid_row(isin="NOT-AN-ISIN")])

    with pytest.raises(ValueError, match="Invalid ISIN"):
        load_nse_snapshot(path)


def test_loader_rejects_implausible_yield(tmp_path):
    path = tmp_path / "invalid_yield.csv"
    row = valid_row()
    row[HEADERS[4]] = "150.0"
    write_csv(path, [row])

    with pytest.raises(ValueError, match="Implausible weighted average yield"):
        load_nse_snapshot(path)


def test_loader_rejects_negative_price(tmp_path):
    path = tmp_path / "negative_price.csv"
    row = valid_row()
    row[HEADERS[2]] = "-10"
    write_csv(path, [row])

    with pytest.raises(ValueError, match="Negative weighted average price"):
        load_nse_snapshot(path)


def test_loader_rejects_non_integer_trade_count(tmp_path):
    path = tmp_path / "invalid_count.csv"
    row = valid_row()
    row[HEADERS[7]] = "2.5"
    write_csv(path, [row])

    with pytest.raises(ValueError, match="non-negative integer"):
        load_nse_snapshot(path)

def test_maturity_parser_maps_two_digit_years_to_twenty_first_century():
    assert parse_maturity_date("ISSUER 7.00 NCD 01JA80 FVRS1LAC") == date(2080, 1, 1)
    assert parse_maturity_date("ISSUER 7.00 NCD 01JA99 FVRS1LAC") == date(2099, 1, 1)
