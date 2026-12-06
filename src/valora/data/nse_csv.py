"""Ingestion and validation for publicly reported NSE corporate-bond CSV data.

The source file contains ISIN-level aggregates, not individual trade records.
Unknown fields remain unknown; this module does not infer trade dates, ratings,
sectors, face values, or coupon-payment conventions.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable


NSE_SOURCE_URL = (
    "https://www.nseindia.in/market-data/"
    "debt-market-reporting-corporate-bonds-traded-on-exchange"
)
SNAPSHOT_DATE = date(2026, 12, 6)

_MONTHS = {
    "JA": 1, "FB": 2, "MR": 3, "AP": 4,
    "MY": 5, "JN": 6, "JU": 6, "JL": 7, "AG": 8,
    "SP": 9, "OT": 10, "NV": 11, "DC": 12,
}

_MATURITY_PATTERN = re.compile(
    r"(?<!\d)(\d{2})(JA|FB|MR|AP|MY|JN|JU|JL|AG|SP|OT|NV|DC)(\d{2})(?!\d)"
)
_COUPON_PATTERN = re.compile(
    r"(?<![\d.])(\d{1,2}(?:\.\d{1,4})?)\s*"
    r"(?:NCD|BD|BOND|LOA)(?=\s|\d|$)",
    re.IGNORECASE,
)
_ISIN_PATTERN = re.compile(r"^[A-Z]{2}[A-Z0-9]{10}$")


def is_valid_isin(value: str) -> bool:
    """Return True when value matches the 12-character alphanumeric ISIN format."""
    if not isinstance(value, str):
        return False
    return bool(_ISIN_PATTERN.fullmatch(value.strip().upper()))


@dataclass(frozen=True)
class NSEBondRecord:
    """One ISIN-level aggregate row from the NSE corporate-bond report."""

    isin: str
    descriptor: str
    weighted_average_price: float | None
    last_trade_price: float | None
    weighted_average_yield_pct: float | None
    last_trade_yield_pct: float | None
    value_crore: float | None
    trade_count: int | None
    parsed_coupon_pct: float | None
    parsed_maturity_date: date | None


@dataclass(frozen=True)
class NSESnapshot:
    """Parsed records plus reproducibility and source provenance."""

    source_path: str
    source_url: str
    retrieved_on: date
    sha256: str
    records: tuple[NSEBondRecord, ...]


def _normalise_header(value: str) -> str:
    return " ".join(value.replace("\ufeff", "").split()).strip().upper()


def _find_column(headers: Iterable[str], required_tokens: tuple[str, ...]) -> str:
    """Find a column by required normalized header tokens."""
    for header in headers:
        normalized = _normalise_header(header)
        if all(token in normalized for token in required_tokens):
            return header
    raise ValueError(
        f"Could not find CSV column containing all of: {required_tokens}"
    )


def _optional_float(value: str | None, field: str) -> float | None:
    if value is None or not value.strip():
        return None
    cleaned = value.strip().replace(",", "").replace("₹", "")
    if cleaned in {"-", "--", "NA", "N/A"}:
        return None
    try:
        number = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric value for {field}: {value!r}") from exc
    if not (number == number and abs(number) != float("inf")):
        raise ValueError(f"Non-finite numeric value for {field}: {value!r}")
    return number


def _optional_int(value: str | None, field: str) -> int | None:
    number = _optional_float(value, field)
    if number is None:
        return None
    if not number.is_integer() or number < 0:
        raise ValueError(f"{field} must be a non-negative integer: {value!r}")
    return int(number)


def parse_coupon_pct(descriptor: str) -> float | None:
    """Extract a coupon only when a numeric value precedes a known instrument token."""
    matches = _COUPON_PATTERN.findall(descriptor)
    if len(matches) != 1:
        return None
    coupon = float(matches[0])
    if not 0.0 <= coupon <= 100.0:
        return None
    return coupon


def parse_maturity_date(descriptor: str) -> date | None:
    """Parse the maturity token before the face-value section.

    NSE descriptors can also contain a separate LOAUPTO date. Restricting
    maturity parsing to the descriptor prefix before FV avoids treating that
    later option date as the bond maturity.
    """
    upper = descriptor.upper()
    face_value_marker = re.search(r"\bFV", upper)
    maturity_section = upper[:face_value_marker.start()] if face_value_marker else upper

    matches = list(_MATURITY_PATTERN.finditer(maturity_section))
    if len(matches) != 1:
        return None

    day_text, month_code, year_text = matches[0].groups()
    day = int(day_text)
    year_suffix = int(year_text)

    # Two-digit years 00-79 map to 2000-2079; 80-99 map to 1980-1999.
    # Interpret two-digit NSE maturity years consistently as 20YY.
    year = 2000 + year_suffix

    try:
        return date(year, _MONTHS[month_code], day)
    except ValueError:
        return None


def load_nse_snapshot(
    path: str | Path,
    retrieved_on: date = SNAPSHOT_DATE,
) -> NSESnapshot:
    """Load, validate and fingerprint an NSE corporate-bond CSV snapshot."""
    if not isinstance(retrieved_on, date) or isinstance(retrieved_on, datetime):
        raise ValueError("retrieved_on must be a calendar date")

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"NSE CSV file not found: {source_path}")

    raw_bytes = source_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()

    with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV has no header row")

        headers = reader.fieldnames
        columns = {
            "isin": _find_column(headers, ("ISIN",)),
            "descriptor": _find_column(headers, ("DESCRIPTOR",)),
            "wap": _find_column(headers, ("WEIGHTED AVERAGE PRICE",)),
            "last_price": _find_column(headers, ("LAST TRADE PRICE",)),
            "way": _find_column(headers, ("AVERAGE YIELD", "YTM")),
            "last_yield": _find_column(headers, ("LAST TRADE YIELD",)),
            "value": _find_column(headers, ("VALUE", "CRORES")),
            "trades": _find_column(headers, ("NO. OF TRADES",)),
        }

        records: list[NSEBondRecord] = []
        seen_isins: set[str] = set()

        for row_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"Malformed CSV row {row_number}: unexpected or missing columns"
                )
            isin = (row.get(columns["isin"]) or "").strip().upper()
            descriptor = (row.get(columns["descriptor"]) or "").strip()

            if not is_valid_isin(isin):
                raise ValueError(
                    f"Invalid ISIN at CSV row {row_number}: {isin!r}"
                )
            if isin in seen_isins:
                raise ValueError(f"Duplicate ISIN at CSV row {row_number}: {isin}")
            if not descriptor:
                raise ValueError(f"Missing descriptor at CSV row {row_number}")

            way = _optional_float(row.get(columns["way"]), "weighted average yield")
            last_yield = _optional_float(
                row.get(columns["last_yield"]), "last trade yield"
            )
            wap = _optional_float(row.get(columns["wap"]), "weighted average price")
            last_price = _optional_float(
                row.get(columns["last_price"]), "last trade price"
            )
            value = _optional_float(row.get(columns["value"]), "value in crore")
            trades = _optional_int(row.get(columns["trades"]), "trade count")

            for field, number in (
                ("weighted average yield", way),
                ("last trade yield", last_yield),
            ):
                if number is not None and not 0.0 < number < 100.0:
                    raise ValueError(
                        f"Implausible {field} at CSV row {row_number}: {number}"
                    )

            for field, number in (
                ("weighted average price", wap),
                ("last trade price", last_price),
            ):
                if number is not None and number < 0.0:
                    raise ValueError(
                        f"Negative {field} at CSV row {row_number}: {number}"
                    )
                if number is not None and number == 0.0:
                    raise ValueError(
                        f"Zero {field} at CSV row {row_number}: {number}"
                    )

            if value is not None and value < 0.0:
                raise ValueError(
                    f"Negative value in crore at CSV row {row_number}: {value}"
                )

            seen_isins.add(isin)
            records.append(
                NSEBondRecord(
                    isin=isin,
                    descriptor=descriptor,
                    weighted_average_price=wap,
                    last_trade_price=last_price,
                    weighted_average_yield_pct=way,
                    last_trade_yield_pct=last_yield,
                    value_crore=value,
                    trade_count=trades,
                    parsed_coupon_pct=parse_coupon_pct(descriptor),
                    parsed_maturity_date=parse_maturity_date(descriptor),
                )
            )

    if not records:
        raise ValueError("NSE CSV contains no data records")

    return NSESnapshot(
        source_path=str(source_path),
        source_url=NSE_SOURCE_URL,
        retrieved_on=retrieved_on,
        sha256=digest,
        records=tuple(records),
    )
