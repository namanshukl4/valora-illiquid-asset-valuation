"""VALORA command-line demonstration."""

import json

from valora.data.synthetic import build_demo_request
from valora.pricing.engine import value_bond


def main() -> None:
    """Run the synthetic end-to-end valuation demonstration."""

    request = build_demo_request()
    outcome = value_bond(request)

    print("=" * 68)
    print("VALORA — Probabilistic Valuation & Uncertainty Intelligence Engine")
    print("=" * 68)
    print("DEMONSTRATION DATA: SYNTHETIC — NOT REAL MARKET OBSERVATIONS")
    print()

    print("Target security:", request.bond.security_id)
    print("Sector:", request.bond.sector)
    print("Credit rating:", request.bond.rating)
    print("Maturity:", f"{request.bond.maturity_years} years")
    print("Comparable observations:", len(request.observations))
    print()

    print("VALUATION OUTPUT")
    print("-" * 68)

    if outcome.valuation is None:
        print("Status: ABSTAINED")
        print("Reliability score:", f"{outcome.reliability_score:.4f}")
        print("Reasons:")
        for reason in outcome.reasons:
            print(" -", reason)
    else:
        valuation = outcome.valuation

        print("Status:", valuation.status)
        print("Fair value:", f"{valuation.fair_value:.2f}")
        print(
            "Indicative value interval:",
            f"{valuation.lower_bound:.2f} - {valuation.upper_bound:.2f}",
        )
        print("Estimated yield:", f"{valuation.estimated_yield:.4%}")
        print("Benchmark yield:", f"{valuation.benchmark_yield:.4%}")
        print("Estimated spread:", f"{valuation.estimated_spread:.4%}")
        print("Usable comparables:", valuation.comparable_count)
        print(
            "Effective comparable count:",
            f"{valuation.effective_comparable_count:.2f}",
        )
        print("Reliability heuristic:", f"{valuation.reliability_score:.4f}")

        print()
        print("EXPLANATION")
        for reason in valuation.explanation:
            print(" -", reason)

    print()
    print("STRUCTURED OUTPUT")
    print(json.dumps(outcome.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
