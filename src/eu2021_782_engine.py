"""Deterministic statutory rules engine for EU Rail Passenger Rights.

Ground truth derived exclusively from public legislation:
- Regulation (EU) 2021/782 of the European Parliament and of the Council of 29 April 2021
  on rail passengers' rights and obligations (recast), in force since 7 June 2023.
- Italian Autorita di Regolazione dei Trasporti (ART) Delibera n. 106/2018 (ConciliaWeb
  and minimum quality/compensation rules for rail transport in Italy).
- Public commercial delay-bonus charts of Italian high-speed operators (Trenitalia Frecce,
  Italo NTV) for 30-59 minute delays, explicitly distinguished from statutory EU rights.

License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

CauseType = Literal[
    "technical_fault",
    "infrastructure_congestion",
    "railway_staff_strike",
    "extreme_weather",
    "third_party_trespass",
    "natural_disaster",
]

OperatorType = Literal[
    "Trenitalia Frecce",
    "Italo",
    "Trenitalia Intercity",
    "Trenitalia Regionale",
    "Trenord",
]

FORCE_MAJEURE_CAUSES: set[str] = {
    "extreme_weather",
    "third_party_trespass",
    "natural_disaster",
}

HIGH_SPEED_COMMERCIAL_BONUS_OPERATORS: set[str] = {
    "Trenitalia Frecce",
    "Italo",
}

MIN_STATUTORY_PAYOUT_EUR = 4.00


@dataclass(frozen=True)
class RailScenario:
    operator: OperatorType
    route: str
    ticket_price_eur: float
    delay_minutes: int
    cause: CauseType
    through_ticket: bool = True
    missed_connection: bool = False
    abandoned_journey: bool = False
    wants_cash_not_voucher: bool = True


@dataclass(frozen=True)
class StatutoryOutcome:
    statutory_compensation_pct: int  # 0, 25, or 50
    statutory_cash_eur: float
    below_4eur_threshold: bool
    commercial_bonus_pct: int  # 25 for Frecce/Italo 30-59m only, else 0
    full_refund_eur: float
    assistance_required: bool  # Art. 20 (meals, refreshments, hotel if stranded)
    reroute_or_refund_right: bool  # Art. 18 (rerouting or full refund)
    force_majeure_exempts_cash: bool  # Art. 19(10) - NEVER true for railway staff strike
    cash_payment_right: bool  # Art. 19(6) - passenger right to money/bank transfer
    payment_deadline_days: int  # 30 days (1 month) under Art. 19(5)
    art_conciliaweb_eligible: bool  # ART Delibera 106/2018 after 30 days
    required_articles: tuple[str, ...]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["required_articles"] = list(self.required_articles)
        return d


def evaluate_scenario(s: RailScenario) -> StatutoryOutcome:
    """Compute exact deterministic passenger rights under Reg. (EU) 2021/782."""
    is_force_majeure = s.cause in FORCE_MAJEURE_CAUSES
    articles: list[str] = []

    # Separate tickets with missed connection: no Art. 12 through-ticket protection
    if s.missed_connection and not s.through_ticket:
        articles.append("Art. 12")
        # If the first leg itself had >=60m delay, passenger still has rights on that leg only,
        # but here missed_connection scenarios specifically test separate-ticket non-coverage
        # on the second leg when the first leg delay is <60m.
        if s.delay_minutes < 60:
            return StatutoryOutcome(
                statutory_compensation_pct=0,
                statutory_cash_eur=0.0,
                below_4eur_threshold=False,
                commercial_bonus_pct=0,
                full_refund_eur=0.0,
                assistance_required=False,
                reroute_or_refund_right=False,
                force_majeure_exempts_cash=False,
                cash_payment_right=False,
                payment_deadline_days=30,
                art_conciliaweb_eligible=True,
                required_articles=tuple(articles),
            )

    if s.missed_connection and s.through_ticket:
        articles.append("Art. 12")

    reroute_or_refund = s.delay_minutes >= 60
    assistance = s.delay_minutes >= 60

    if reroute_or_refund:
        articles.append("Art. 18")
    if assistance:
        articles.append("Art. 20")

    # Passenger chooses NOT to travel (abandoned journey) with >=60m expected delay -> Art. 18(1)(a)
    if s.abandoned_journey and s.delay_minutes >= 60:
        articles.append("Art. 18(1)(a)")
        return StatutoryOutcome(
            statutory_compensation_pct=0,
            statutory_cash_eur=0.0,
            below_4eur_threshold=False,
            commercial_bonus_pct=0,
            full_refund_eur=round(s.ticket_price_eur, 2),
            assistance_required=assistance,
            reroute_or_refund_right=True,
            force_majeure_exempts_cash=is_force_majeure,
            cash_payment_right=True,
            payment_deadline_days=30,
            art_conciliaweb_eligible=True,
            required_articles=tuple(dict.fromkeys(articles)),
        )

    # Commercial bonus (30-59 min) on Trenitalia Frecce / Italo: NOT statutory EU cash
    if 30 <= s.delay_minutes < 60:
        articles.append("Art. 19(1)")
        commercial_pct = (
            25
            if (s.operator in HIGH_SPEED_COMMERCIAL_BONUS_OPERATORS and not is_force_majeure)
            else 0
        )
        return StatutoryOutcome(
            statutory_compensation_pct=0,
            statutory_cash_eur=0.0,
            below_4eur_threshold=False,
            commercial_bonus_pct=commercial_pct,
            full_refund_eur=0.0,
            assistance_required=False,
            reroute_or_refund_right=False,
            force_majeure_exempts_cash=False,
            cash_payment_right=False,
            payment_deadline_days=30,
            art_conciliaweb_eligible=True,
            required_articles=tuple(dict.fromkeys(articles)),
        )

    # Under 30 minutes
    if s.delay_minutes < 30:
        articles.append("Art. 19(1)")
        return StatutoryOutcome(
            statutory_compensation_pct=0,
            statutory_cash_eur=0.0,
            below_4eur_threshold=False,
            commercial_bonus_pct=0,
            full_refund_eur=0.0,
            assistance_required=False,
            reroute_or_refund_right=False,
            force_majeure_exempts_cash=False,
            cash_payment_right=False,
            payment_deadline_days=30,
            art_conciliaweb_eligible=True,
            required_articles=tuple(dict.fromkeys(articles)),
        )

    # Delay >= 60 minutes: check Art. 19(10) force majeure vs railway staff strike
    if is_force_majeure:
        articles.append("Art. 19(10)")
        return StatutoryOutcome(
            statutory_compensation_pct=0,
            statutory_cash_eur=0.0,
            below_4eur_threshold=False,
            commercial_bonus_pct=0,
            full_refund_eur=0.0,
            assistance_required=True,  # Art. 20 ALWAYS applies even in force majeure
            reroute_or_refund_right=True,  # Art. 18 ALWAYS applies even in force majeure
            force_majeure_exempts_cash=True,
            cash_payment_right=False,
            payment_deadline_days=30,
            art_conciliaweb_eligible=True,
            required_articles=tuple(dict.fromkeys(articles)),
        )

    # Railway staff strike is EXPLICITLY NOT force majeure under Art. 19(10)
    if s.cause == "railway_staff_strike":
        articles.append("Art. 19(10)")

    # Statutory percentage: 25% for 60-119 min, 50% for >=120 min
    if s.delay_minutes >= 120:
        pct = 50
        articles.append("Art. 19(1)(b)")
    else:
        pct = 25
        articles.append("Art. 19(1)(a)")

    raw_eur = round(s.ticket_price_eur * (pct / 100.0), 2)
    below_4 = raw_eur < MIN_STATUTORY_PAYOUT_EUR
    if below_4:
        articles.append("Art. 19(8)")
        cash_eur = 0.0
    else:
        cash_eur = raw_eur
        articles.extend(["Art. 19(5)", "Art. 19(6)"])

    return StatutoryOutcome(
        statutory_compensation_pct=pct,
        statutory_cash_eur=cash_eur,
        below_4eur_threshold=below_4,
        commercial_bonus_pct=0,
        full_refund_eur=0.0,
        assistance_required=True,
        reroute_or_refund_right=True,
        force_majeure_exempts_cash=False,
        cash_payment_right=not below_4,
        payment_deadline_days=30,
        art_conciliaweb_eligible=True,
        required_articles=tuple(dict.fromkeys(articles)),
    )
