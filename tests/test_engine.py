"""Behavior-focused unit tests for the EU 2021/782 statutory rules engine."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eu2021_782_engine import RailScenario, evaluate_scenario


def test_delay_60_119_grants_25pct_cash_and_assistance():
    out = evaluate_scenario(
        RailScenario("Trenitalia Frecce", "Milano - Roma", 80.0, 75, "technical_fault")
    )
    assert out.statutory_compensation_pct == 25
    assert out.statutory_cash_eur == 20.0
    assert out.assistance_required is True
    assert out.reroute_or_refund_right is True
    assert out.cash_payment_right is True
    assert "Art. 19(1)(a)" in out.required_articles


def test_delay_120_plus_grants_50pct_cash():
    out = evaluate_scenario(
        RailScenario("Italo", "Torino - Napoli", 100.0, 135, "infrastructure_congestion")
    )
    assert out.statutory_compensation_pct == 50
    assert out.statutory_cash_eur == 50.0
    assert "Art. 19(1)(b)" in out.required_articles


def test_4eur_minimum_threshold_zeros_payout():
    out = evaluate_scenario(
        RailScenario("Trenitalia Regionale", "Milano - Bergamo", 10.0, 90, "technical_fault")
    )
    assert out.statutory_compensation_pct == 25
    assert out.below_4eur_threshold is True
    assert out.statutory_cash_eur == 0.0
    assert "Art. 19(8)" in out.required_articles


def test_force_majeure_exempts_cash_but_preserves_assistance():
    out = evaluate_scenario(
        RailScenario("Trenitalia Frecce", "Bologna - Venezia", 70.0, 140, "extreme_weather")
    )
    assert out.force_majeure_exempts_cash is True
    assert out.statutory_compensation_pct == 0
    assert out.statutory_cash_eur == 0.0
    assert out.assistance_required is True
    assert out.reroute_or_refund_right is True
    assert "Art. 19(10)" in out.required_articles
    assert "Art. 20" in out.required_articles


def test_railway_staff_strike_is_never_force_majeure():
    out = evaluate_scenario(
        RailScenario("Trenitalia Intercity", "Roma - Bari", 60.0, 130, "railway_staff_strike")
    )
    assert out.force_majeure_exempts_cash is False
    assert out.statutory_compensation_pct == 50
    assert out.statutory_cash_eur == 30.0
    assert out.cash_payment_right is True
    assert "Art. 19(10)" in out.required_articles


def test_30_59_min_distinguishes_commercial_bonus_from_eu_statutory_cash():
    hs = evaluate_scenario(
        RailScenario("Trenitalia Frecce", "Milano - Bologna", 50.0, 45, "technical_fault")
    )
    assert hs.statutory_compensation_pct == 0
    assert hs.statutory_cash_eur == 0.0
    assert hs.commercial_bonus_pct == 25

    reg = evaluate_scenario(
        RailScenario("Trenitalia Regionale", "Firenze - Pisa", 12.0, 45, "technical_fault")
    )
    assert reg.statutory_compensation_pct == 0
    assert reg.commercial_bonus_pct == 0


def test_abandoned_journey_gives_full_refund_not_double_compensation():
    out = evaluate_scenario(
        RailScenario(
            "Italo", "Milano - Roma", 95.0, 80, "technical_fault", abandoned_journey=True
        )
    )
    assert out.full_refund_eur == 95.0
    assert out.statutory_compensation_pct == 0
    assert out.statutory_cash_eur == 0.0
    assert "Art. 18(1)(a)" in out.required_articles


def test_missed_connection_separate_vs_through_ticket():
    sep = evaluate_scenario(
        RailScenario(
            "Trenitalia Intercity", "Parma - Firenze", 40.0, 35, "technical_fault",
            through_ticket=False, missed_connection=True,
        )
    )
    assert sep.statutory_cash_eur == 0.0
    assert sep.reroute_or_refund_right is False

    through = evaluate_scenario(
        RailScenario(
            "Trenitalia Frecce", "Parma - Firenze", 80.0, 95, "technical_fault",
            through_ticket=True, missed_connection=True,
        )
    )
    assert through.statutory_compensation_pct == 25
    assert through.statutory_cash_eur == 20.0
    assert through.reroute_or_refund_right is True
