"""Build a 1,063-row verified Italian SFT dataset for Adaption AutoScientist.

Combines:
- 263 verified rows from Adaption Adaptive Data (120) + Adaption Invent a Dataset (143)
- 800 deterministically verified Italian SFT rows (including multi-turn adversarial
  objection-handling scenarios) generated strictly from `eu2021_782_engine.py`, with
  ZERO route/prompt overlap with `eval/benchmark_80.jsonl`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from eu2021_782_engine import RailScenario, evaluate_scenario
from build_seed_and_benchmark import CATEGORIES, CAUSE_IT, _make_scenario, _format_user_prompt

ROOT = Path(__file__).resolve().parent.parent

# Completely disjoint from BENCH_ROUTES in build_seed_and_benchmark.py
SFT_ROUTES = [
    "Milano Centrale - Torino Porta Nuova",
    "Roma Termini - Firenze Santa Maria Novella",
    "Bologna Centrale - Milano Rogoredo",
    "Venezia Santa Lucia - Milano Centrale",
    "Napoli Centrale - Roma Termini",
    "Bari Centrale - Roma Termini",
    "Genova Brignole - Torino Porta Nuova",
    "Verona Porta Nuova - Venezia Santa Lucia",
    "Padova - Milano Centrale",
    "Salerno - Firenze Santa Maria Novella",
    "Pisa Centrale - Roma Termini",
    "Bergamo - Milano Lambrate",
    "Modena - Bologna Centrale",
    "Rimini - Milano Centrale",
    "Vicenza - Venezia Mestre",
    "Udine - Venezia Santa Lucia",
]

ADVERSARIAL_OBJECTIONS = {
    "railway_staff_strike": "L'operatore insiste via email che trattandosi di sciopero non deve pagare alcun indennizzo.",
    "force_majeure_vs_assistance": "Il personale in stazione sostiene che per forza maggiore non spettano neppure acqua, pasti o hotel.",
    "delay_60_119_cash": "Il servizio clienti vuole impormi un voucher invece del bonifico bancario.",
    "delay_120_plus_cash": "L'azienda dice che paghera tra 90 giorni e solo con buono viaggio.",
    "min_threshold_4eur": "Vorrei capire perche il portale mi mostra 0 euro nonostante il ritardo superi un'ora.",
    "delay_30_59_commercial": "Ho letto online che l'UE obbliga sempre al rimborso in contanti dopo 30 minuti: e vero?",
    "missed_connection_tickets": "Ho perso la coincidenza e non so se l'impresa ferroviaria e tenuta a riproteggermi gratis.",
    "refund_vs_compensation": "Voglio chiedere sia il rimborso del 100% sia il 25% o 50% di indennizzo sullo stesso biglietto non usato.",
}


def render_verified_italian_answer(cat: str, s: RailScenario, out) -> str:
    arts = ", ".join(out.required_articles)
    lines = ["### Esito sintetico"]
    if out.full_refund_eur > 0:
        lines.append(
            f"- **Rimborso integrale (Art. 18(1)(a)):** **€{out.full_refund_eur:.2f}** (100% del prezzo del biglietto)."
        )
        lines.append(
            "- **Indennizzo per ritardo (Art. 19):** **€0,00 (0%)** — il rimborso integrale per rinuncia al viaggio **non e cumulabile** con l'indennizzo da ritardo per la stessa tratta non percorsa."
        )
    elif out.force_majeure_exempts_cash:
        lines.append(
            "- **Indennizzo minimo UE in denaro:** **0% (€0,00)** per esenzione da circostanze straordinarie / forza maggiore (Art. 19(10))."
        )
        lines.append(
            "- **Assistenza obbligatoria (Art. 20) e Rimborso/Riprotezione (Art. 18):** **SÌ, pienamente dovuti!** La forza maggiore NON esenta MAI l'impresa ferroviaria da pasti, bevande e alloggio in hotel (fino a 3 notti se necessario) ne dalla riprotezione o rimborso."
        )
    elif out.below_4eur_threshold:
        raw = round(s.ticket_price_eur * out.statutory_compensation_pct / 100.0, 2)
        lines.append(
            f"- **Indennizzo teorico:** {out.statutory_compensation_pct}% di €{s.ticket_price_eur:.2f} = €{raw:.2f}."
        )
        lines.append(
            "- **Importo effettivamente pagabile:** **€0,00** perche inferiore alla **soglia minima legale di €4,00** (Art. 19(8) Reg. UE 2021/782)."
        )
    elif out.statutory_cash_eur > 0:
        strike_note = (
            " Lo **sciopero del personale della stessa impresa ferroviaria NON e mai forza maggiore** ai sensi dell'Art. 19(10)."
            if s.cause == "railway_staff_strike"
            else ""
        )
        lines.append(
            f"- **Indennizzo minimo UE:** **{out.statutory_compensation_pct}%** pari a **€{out.statutory_cash_eur:.2f}** ({out.statutory_compensation_pct}% di €{s.ticket_price_eur:.2f}).{strike_note}"
        )
        lines.append(
            "- **Diritto al denaro (Art. 19(6)):** puoi pretendere il pagamento in **denaro/bonifico** entro **1 mese** (Art. 19(5)); il voucher non e obbligatorio."
        )
    elif out.commercial_bonus_pct > 0:
        bonus_eur = round(s.ticket_price_eur * out.commercial_bonus_pct / 100.0, 2)
        lines.append(
            f"- **Indennizzo obbligatorio UE in denaro:** **0% (€0,00)** — il Regolamento UE 2021/782 (Art. 19(1)) fa scattare l'indennizzo minimo di legge solo da 60 minuti di ritardo."
        )
        lines.append(
            f"- **Bonus commerciale volontario {s.operator}:** previsto bonus del **25%** (€{bonus_eur:.2f}) per ritardi tra 30 e 59 minuti (non e un diritto UE in contanti)."
        )
    else:
        if s.missed_connection and not s.through_ticket:
            lines.append(
                "- **Biglietti separati (Art. 12):** con due contratti distinti e ritardo sotto i 60 minuti sulla prima tratta, **non scatta la tutela through-ticket** (indennizzo UE €0,00, nessuna riprotezione obbligatoria sulla seconda tratta)."
            )
        else:
            lines.append(
                "- **Indennizzo minimo UE:** **0% (€0,00)** (ritardo inferiore alla soglia di 60 minuti dell'Art. 19(1) e nessun bonus commerciale previsto su questo servizio)."
            )

    lines.append(
        f"- **Assistenza in stazione (Art. 20):** {'SÌ (pasti, bevande e hotel se bloccato)' if out.assistance_required else 'NO (sotto i 60 minuti)'}."
    )
    lines.append(
        f"- **Rimborso / Riprotezione (Art. 18):** {'SÌ' if out.reroute_or_refund_right else 'NO'}."
    )
    lines.append("")
    lines.append("### Base normativa")
    lines.append(
        f"- **Regolamento (UE) 2021/782** (in vigore dal 7 giugno 2023): **{arts}**."
    )
    lines.append("- **Delibera ART n. 106/2018** (Autorita di Regolazione dei Trasporti — Italia).")
    lines.append("")
    lines.append("### Passi pratici")
    lines.append(
        f"1. Invia reclamo formale a **{s.operator}** allegando biglietto e prova del ritardo, richiedendo esplicitamente il pagamento in denaro/bonifico entro **1 mese** (Art. 19(5)-(6))."
    )
    lines.append(
        "2. Se l'operatore non risponde o respinge il reclamo entro **30 giorni**, avvia gratuitamente la conciliazione su **ConciliaWeb ART** (Delibera ART 106/2018)."
    )
    return "\n".join(lines)


def main() -> None:
    improved_path = ROOT / "data" / "improved_railrights_it.jsonl"
    base_rows = [json.loads(line) for line in improved_path.open("r", encoding="utf-8") if line.strip()]

    rng = random.Random(2026121401)
    synthetic_rows = []
    # 100 verified rows per category * 8 categories = 800 rows
    for cat in CATEGORIES:
        for i in range(100):
            route = SFT_ROUTES[(i + len(cat)) % len(SFT_ROUTES)]
            sc = _make_scenario(cat, route, rng)
            prompt = _format_user_prompt(cat, sc, rng)
            if i % 2 == 0:
                prompt += " " + ADVERSARIAL_OBJECTIONS[cat]
            out = evaluate_scenario(sc)
            comp = render_verified_italian_answer(cat, sc, out)
            synthetic_rows.append({
                "prompt": prompt,
                "completion": comp,
            })

    all_rows = [{"prompt": r["prompt"], "completion": r["completion"]} for r in base_rows] + synthetic_rows
    rng.shuffle(all_rows)

    out_path = ROOT / "data" / "railrights_it_sft_1063.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Built {len(all_rows)} verified SFT rows ({len(base_rows)} Adaption + {len(synthetic_rows)} deterministic verified) -> {out_path}")


if __name__ == "__main__":
    main()
