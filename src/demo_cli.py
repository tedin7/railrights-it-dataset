"""Interactive CLI demo for the RailRights-IT EU 2021/782 statutory rules engine.

Usage:
  python3 src/demo_cli.py --operator "Trenitalia Frecce" --price 84 --delay 130 --cause railway_staff_strike
"""

from __future__ import annotations

import argparse
import json

from eu2021_782_engine import RailScenario, evaluate_scenario


def main() -> None:
    p = argparse.ArgumentParser(description="RailRights-IT Deterministic EU 2021/782 Calculator")
    p.add_argument("--operator", default="Trenitalia Frecce")
    p.add_argument("--route", default="Milano Centrale - Roma Termini")
    p.add_argument("--price", type=float, default=84.0)
    p.add_argument("--delay", type=int, default=130)
    p.add_argument(
        "--cause",
        default="railway_staff_strike",
        choices=[
            "technical_fault",
            "infrastructure_congestion",
            "railway_staff_strike",
            "extreme_weather",
            "third_party_trespass",
            "natural_disaster",
        ],
    )
    p.add_argument("--separate-tickets", action="store_true")
    p.add_argument("--missed-connection", action="store_true")
    p.add_argument("--abandoned", action="store_true")
    args = p.parse_args()

    sc = RailScenario(
        operator=args.operator,
        route=args.route,
        ticket_price_eur=args.price,
        delay_minutes=args.delay,
        cause=args.cause,
        through_ticket=not args.separate_tickets,
        missed_connection=args.missed_connection,
        abandoned_journey=args.abandoned,
    )
    out = evaluate_scenario(sc)
    print(json.dumps({"scenario": sc.__dict__, "statutory_outcome": out.to_dict()}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
