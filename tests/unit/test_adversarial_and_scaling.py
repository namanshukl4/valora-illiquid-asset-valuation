"""Adversarial input validation, dynamic issuer mapping, and scaling stress tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from valora.comparables.nse_selection import NSESelectionConfig, select_nse_comparables
from valora.comparables.weighting import weight_comparables
from valora.core.models import Bond, TradeObservation, ValuationRequest
from valora.data.nse_csv import load_nse_snapshot
from valora.main import build_nse_report, load_issuer_mapping, main as cli_main
from valora.pricing.engine import value_bond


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


def _write_raw_csv(path: Path, raw_text: str) -> Path:
    path.write_text(raw_text, encoding="utf-8")
    return path


def test_adversarial_csv_malformed_columns_and_zero_price_rejected(tmp_path):
    header_line = ",".join(f'"{h}"' for h in HEADERS)
    # Extra column triggers None key in DictReader
    extra_col = tmp_path / "extra_col.csv"
    _write_raw_csv(
        extra_col,
        header_line + '\n"INE556F08LA4","SIDBI 6.74 BD 10JN29 FVRS1LAC",97.0,97.0,8.4,8.4,10,1,"EXTRA"\n',
    )
    with pytest.raises(ValueError, match="Malformed CSV row"):
        load_nse_snapshot(extra_col)

    # Truncated row triggers None value in DictReader
    missing_col = tmp_path / "missing_col.csv"
    _write_raw_csv(
        missing_col,
        header_line + '\n"INE556F08LA4","SIDBI 6.74 BD 10JN29 FVRS1LAC",97.0\n',
    )
    with pytest.raises(ValueError, match="Malformed CSV row"):
        load_nse_snapshot(missing_col)

    # Zero weighted average price rejected
    zero_price = tmp_path / "zero_price.csv"
    _write_raw_csv(
        zero_price,
        header_line + '\n"INE556F08LA4","SIDBI 6.74 BD 10JN29 FVRS1LAC",0.0,97.0,8.4,8.4,10,1\n',
    )
    with pytest.raises(ValueError, match="Zero weighted average price"):
        load_nse_snapshot(zero_price)

    # NaN yield rejected
    nan_yield = tmp_path / "nan_yield.csv"
    _write_raw_csv(
        nan_yield,
        header_line + '\n"INE556F08LA4","SIDBI 6.74 BD 10JN29 FVRS1LAC",97.0,97.0,NaN,8.4,10,1\n',
    )
    with pytest.raises(ValueError, match="Non-finite numeric value"):
        load_nse_snapshot(nan_yield)


def test_custom_multi_issuer_mapping_and_dynamic_thresholds(tmp_path):
    # Use NABARD bonds present in the actual NSE snapshot without hardcoding in source!
    custom_map = {
        "INE261F08EY6": "NABARD",
        "INE261F08EU4": "NABARD",
        "INE261F08EV2": "NABARD",
        "INE261F08EF5": "NABARD",
        "INE261F08EM1": "NABARD",
    }
    map_path = tmp_path / "nabard_map.json"
    map_path.write_text(json.dumps(custom_map), encoding="utf-8")

    loaded = load_issuer_mapping(map_path)
    assert set(loaded) == set(custom_map)

    report = build_nse_report(
        target_isin="INE261F08EU4",
        issuer_key_by_isin=loaded,
        minimum_comparables=2,
        selection_config=NSESelectionConfig(
            max_maturity_gap_days=900,
            max_coupon_gap_pct=2.5,
            maturity_scale_days=365.0,
            coupon_scale_pct=1.0,
        ),
    )
    assert report["target"]["isin"] == "INE261F08EU4"
    assert report["comparable_estimate"]["comparable_security_count"] >= 2
    assert report["comparable_estimate"]["status"] == "SUFFICIENT_COMPARABLES"

    # CLI end-to-end with custom issuer map and custom thresholds
    exit_code = cli_main([
        "--target-isin", "INE261F08EU4",
        "--issuer-map", str(map_path),
        "--minimum-comparables", "2",
        "--max-maturity-gap-days", "900",
        "--max-coupon-gap-pct", "2.5",
        "--json",
    ])
    assert exit_code == 0


def test_issuer_mapping_rejects_malformed_and_conflicting_entries(tmp_path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty JSON object"):
        load_issuer_mapping(bad_json)

    bad_isin = tmp_path / "bad_isin.json"
    bad_isin.write_text('{"NOT-ISIN": "ISSUER"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid ISIN"):
        load_issuer_mapping(bad_isin)

    dup_case = tmp_path / "dup_case.json"
    dup_case.write_text(
        '{"INE556F08LA4": "SIDBI", "ine556f08la4": "OTHER"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate normalized ISIN"):
        load_issuer_mapping(dup_case)

    snapshot = load_nse_snapshot(Path("data/raw/nse_corporate_bond_trades.csv"))
    with pytest.raises(ValueError, match="Conflicting issuer keys"):
        select_nse_comparables(
            snapshot,
            "INE556F08LA4",
            {"INE556F08LA4": "SIDBI", "ine556f08la4": "OTHER"},
        )


def test_stress_100_instruments_and_1000_observations():
    rng = np.random.default_rng(314)
    observations = tuple(
        TradeObservation(
            transaction_id=f"STRESS-TX-{i:04d}",
            security_id=f"STRESS-COMP-{i:04d}",
            issuer=f"Unseen-Issuer-{i % 25:02d}",
            sector="Infrastructure" if i % 2 == 0 else "Power",
            rating="AA" if i % 3 != 0 else "AA+",
            face_value=1000.0,
            coupon_rate=round(float(rng.uniform(0.06, 0.10)), 4),
            maturity_years=int(rng.integers(2, 12)),
            annual_yield=float(rng.uniform(0.075, 0.095)),
            age_days=int(rng.integers(1, 180)),
            liquidity_score=round(float(rng.uniform(0.4, 1.0)), 4),
            quality_score=round(float(rng.uniform(0.6, 1.0)), 4),
        )
        for i in range(1000)
    )

    # Evaluate 100 distinct unseen-issuer target instruments against the 1,000-obs pool.
    for idx in range(100):
        bond = Bond(
            security_id=f"STRESS-TARGET-{idx:03d}",
            issuer=f"Unseen-Issuer-{idx % 25:02d}",
            sector="Infrastructure" if idx % 2 == 0 else "Power",
            rating="AA",
            face_value=1000.0,
            coupon_rate=0.08,
            maturity_years=5 + (idx % 5),
        )
        req = ValuationRequest(bond=bond, benchmark_yield=0.065, observations=observations)
        outcome = value_bond(req)
        assert outcome.status in ("VALUED", "LOW_EVIDENCE")
        assert outcome.valuation is not None
        assert outcome.valuation.comparable_count == 1000


def test_stress_10000_observations_weighting():
    rng = np.random.default_rng(2718)
    observations = tuple(
        TradeObservation(
            transaction_id=f"SCALE-TX-{i:05d}",
            security_id=f"SCALE-COMP-{i:05d}",
            issuer=f"Issuer-{i % 50:02d}",
            sector="Financial Services",
            rating="AA",
            face_value=1000.0,
            coupon_rate=0.08,
            maturity_years=5,
            annual_yield=0.085 + float(rng.normal(0.0, 0.002)),
            age_days=int(rng.integers(0, 180)),
            liquidity_score=0.8,
            quality_score=0.9,
        )
        for i in range(10000)
    )
    target = Bond(
        security_id="SCALE-TARGET",
        issuer="Issuer-00",
        sector="Financial Services",
        rating="AA",
        face_value=1000.0,
        coupon_rate=0.08,
        maturity_years=5,
    )
    weighting = weight_comparables(target, observations)
    assert len(weighting.comparables) == 10000
    assert sum(item.normalized_weight for item in weighting.comparables) == pytest.approx(1.0, abs=1e-9)
    assert weighting.effective_sample_size <= 10000.0 + 1e-9
