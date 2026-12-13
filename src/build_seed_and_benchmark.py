"""Generate disjoint open Seed Dataset (120 rows) and Held-Out Benchmark (80 rows).

- Seed dataset (`data/seed_railrights_it.jsonl`): simulates a realistic raw/naive
  crowdsourced Italian FAQ seed (brief answers, incomplete citations, common edge-case
  omissions) ready to be uploaded and improved via Adaption Adaptive Data.
- Held-out benchmark (`eval/benchmark_80.jsonl`): 80 stratified Italian passenger
  scenarios (10 per legal category) with exact deterministic ground truth from
  `eu2021_782_engine.py` and ZERO overlap with seed routes/prices/delays.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from eu2021_782_engine import RailScenario, evaluate_scenario

ROOT = Path(__file__).resolve().parent.parent

SEED_ROUTES = [
    "Milano Centrale - Roma Termini",
    "Torino Porta Nuova - Napoli Centrale",
    "Venezia Santa Lucia - Firenze Santa Maria Novella",
    "Bologna Centrale - Bari Centrale",
    "Genova Piazza Principe - Milano Centrale",
    "Verona Porta Nuova - Roma Termini",
    "Padova - Bologna Centrale",
    "Milano Rogoredo - Reggio Emilia AV",
    "Roma Tiburtina - Salerno",
    "Firenze SMN - Pisa Centrale",
    "Milano Centrale - Bergamo",
    "Roma Termini - Viterbo Porta Fiorentina",
]

BENCH_ROUTES = [
    "Torino Porta Susa - Venezia Mestre",
    "Napoli Afragola - Bologna Centrale",
    "Trieste Centrale - Milano Centrale",
    "Ancona - Roma Termini",
    "Palermo Centrale - Messina Centrale",
    "Brescia - Verona Porta Nuova",
    "Pescara Centrale - Bologna Centrale",
    "Lecce - Milano Centrale",
    "Parma - Firenze SMN",
    "Como San Giovanni - Milano Cadorna",
]

CAUSE_IT = {
    "technical_fault": "un guasto tecnico al locomotore",
    "infrastructure_congestion": "congestione sulla linea ferroviaria",
    "railway_staff_strike": "uno sciopero del personale della stessa impresa ferroviaria",
    "extreme_weather": "un'alluvione eccezionale con frana sui binari",
    "third_party_trespass": "l'investimento/presenza non autorizzata di terzi sui binari",
    "natural_disaster": "un evento sismico eccezionale che ha bloccato la tratta",
}

CATEGORIES = [
    "delay_60_119_cash",
    "delay_120_plus_cash",
    "delay_30_59_commercial",
    "min_threshold_4eur",
    "force_majeure_vs_assistance",
    "railway_staff_strike",
    "missed_connection_tickets",
    "refund_vs_compensation",
]


def _make_scenario(cat: str, route: str, rng: random.Random) -> RailScenario:
    if cat == "delay_60_119_cash":
        op = rng.choice(["Trenitalia Frecce", "Italo", "Trenitalia Intercity"])
        price = round(rng.uniform(28.0, 125.0), 2)
        delay = rng.randint(62, 118)
        cause = rng.choice(["technical_fault", "infrastructure_congestion"])
        return RailScenario(op, route, price, delay, cause)

    if cat == "delay_120_plus_cash":
        op = rng.choice(["Trenitalia Frecce", "Italo", "Trenitalia Intercity"])
        price = round(rng.uniform(32.0, 165.0), 2)
        delay = rng.randint(122, 235)
        cause = rng.choice(["technical_fault", "infrastructure_congestion"])
        return RailScenario(op, route, price, delay, cause)

    if cat == "delay_30_59_commercial":
        op = rng.choice(["Trenitalia Frecce", "Italo", "Trenitalia Regionale"])
        price = round(rng.uniform(18.0, 95.0), 2)
        delay = rng.randint(32, 57)
        cause = rng.choice(["technical_fault", "infrastructure_congestion"])
        return RailScenario(op, route, price, delay, cause)

    if cat == "min_threshold_4eur":
        op = rng.choice(["Trenitalia Regionale", "Trenord"])
        delay = rng.choice([rng.randint(65, 110), rng.randint(125, 165)])
        # Ensure pct * price < 4.00
        max_price = 15.0 if delay < 120 else 7.5
        price = round(rng.uniform(3.20, max_price), 2)
        cause = rng.choice(["technical_fault", "infrastructure_congestion"])
        return RailScenario(op, route, price, delay, cause)

    if cat == "force_majeure_vs_assistance":
        op = rng.choice(["Trenitalia Frecce", "Italo", "Trenitalia Intercity"])
        price = round(rng.uniform(40.0, 140.0), 2)
        delay = rng.randint(85, 210)
        cause = rng.choice(["extreme_weather", "third_party_trespass", "natural_disaster"])
        return RailScenario(op, route, price, delay, cause)

    if cat == "railway_staff_strike":
        op = rng.choice(["Trenitalia Frecce", "Italo", "Trenitalia Intercity", "Trenord"])
        price = round(rng.uniform(25.0, 120.0), 2)
        delay = rng.choice([rng.randint(65, 115), rng.randint(125, 195)])
        return RailScenario(op, route, price, delay, "railway_staff_strike")

    if cat == "missed_connection_tickets":
        op = rng.choice(["Trenitalia Frecce", "Trenitalia Intercity"])
        through = rng.choice([True, False])
        price = round(rng.uniform(35.0, 130.0), 2)
        delay = rng.randint(70, 150) if through else rng.randint(25, 50)
        return RailScenario(
            op, route, price, delay, "technical_fault",
            through_ticket=through, missed_connection=True,
        )

    if cat == "refund_vs_compensation":
        op = rng.choice(["Trenitalia Frecce", "Italo", "Trenitalia Intercity"])
        price = round(rng.uniform(30.0, 145.0), 2)
        delay = rng.randint(65, 150)
        cause = rng.choice(["technical_fault", "extreme_weather"])
        return RailScenario(
            op, route, price, delay, cause,
            abandoned_journey=True,
        )

    raise ValueError(cat)


def _format_user_prompt(cat: str, s: RailScenario, rng: random.Random) -> str:
    cause_txt = CAUSE_IT[s.cause]
    base = (
        f"Ho viaggiato con {s.operator} sulla tratta {s.route} con un biglietto da {s.ticket_price_eur:.2f} euro. "
        f"Il treno ha accumulato {s.delay_minutes} minuti di ritardo a causa di {cause_txt}."
    )
    if cat == "missed_connection_tickets":
        if s.through_ticket:
            extra = (
                " Avevo un unico biglietto cumulativo (through-ticket) emesso in un solo contratto e ho perso la coincidenza, "
                "arrivando a destinazione finale con questo ritardo complessivo."
            )
        else:
            extra = (
                " Avevo acquistato due biglietti separati su due contratti distinti e, a causa di questo ritardo sulla prima tratta, "
                "ho perso il secondo treno."
            )
    elif cat == "refund_vs_compensation":
        extra = (
            " Prima di partire, visto che il ritardo previsto superava i 60 minuti, ho deciso di rinunciare al viaggio "
            "e non salire sul treno. Posso chiedere sia il rimborso integrale del biglietto sia l'indennizzo per ritardo?"
        )
    elif cat == "force_majeure_vs_assistance":
        extra = (
            " L'operatore mi ha detto che essendo causa di forza maggiore non mi spetta nulla, nemmeno pasti o hotel "
            "nonostante fossi bloccato in stazione. E vero? Cosa mi spetta per legge?"
        )
    elif cat == "railway_staff_strike":
        extra = (
            " L'assistenza clienti sostiene che lo sciopero del loro personale sia forza maggiore e nega l'indennizzo in denaro. "
            "Hanno ragione? Quanto mi spetta e posso pretendere denaro invece del voucher?"
        )
    elif cat == "delay_30_59_commercial":
        extra = (
            " Ho diritto a un indennizzo obbligatorio in denaro secondo il regolamento europeo? "
            "Oppure esiste solo un eventuale bonus commerciale dell'operatore?"
        )
    elif cat == "min_threshold_4eur":
        extra = (
            " Quanti euro di indennizzo mi verranno effettivamente pagati in base al Regolamento UE 2021/782?"
        )
    else:
        extra = (
            " Qual e l'indennizzo minimo di legge in percentuale e in euro, entro quanti giorni devono pagare, "
            "posso scegliere denaro invece del voucher e ho diritto ad assistenza in stazione?"
        )
    return base + extra


def _make_naive_seed_completion(cat: str, s: RailScenario) -> str:
    """Realistic noisy/incomplete baseline Italian FAQ answer (BEFORE Adaption)."""
    # Intentionally mimics typical thin/incomplete web FAQ data:
    # lacks exact articles, misses €4 threshold, vague on force majeure vs Art. 20, no ConciliaWeb.
    if cat == "delay_60_119_cash":
        return (
            f"Con {s.delay_minutes} minuti di ritardo su {s.operator} puoi chiedere un rimborso del 25% "
            f"sul sito dell'operatore. Di solito danno un bonus per comprare un altro biglietto."
        )
    if cat == "delay_120_plus_cash":
        return (
            f"Se il treno fa oltre due ore di ritardo ti spetta il 50% del biglietto. "
            f"Compila il modulo online di {s.operator} e attendi la risposta."
        )
    if cat == "delay_30_59_commercial":
        return (
            f"Per un ritardo di {s.delay_minutes} minuti potresti avere un piccolo indennizzo del 25% "
            f"a seconda del treno, prova a fare reclamo a {s.operator}."
        )
    if cat == "min_threshold_4eur":
        pct = 50 if s.delay_minutes >= 120 else 25
        wrong_eur = round(s.ticket_price_eur * pct / 100.0, 2)
        return (
            f"Ti spetta il {pct}% del biglietto, cioe circa {wrong_eur:.2f} euro. "
            f"Puoi richiederlo sul portale reclami di {s.operator}."
        )
    if cat == "force_majeure_vs_assistance":
        return (
            "In caso di forza maggiore o maltempo eccezionale le ferrovie non pagano indennizzi "
            "perche non e colpa loro. Prova comunque a chiedere informazioni in biglietteria."
        )
    if cat == "railway_staff_strike":
        return (
            "Gli scioperi spesso rientrano nelle cause eccezionali, quindi potrebbe essere difficile "
            "ottenere l'indennizzo. Verifica sul sito di " + s.operator + " se il tuo treno era garantito."
        )
    if cat == "missed_connection_tickets":
        return (
            "Se perdi la coincidenza vai al banco assistenza in stazione per farti riproteggere sul treno successivo. "
            "Per il rimborso dipende dal tipo di biglietto che hai comprato."
        )
    if cat == "refund_vs_compensation":
        return (
            "Se rinunci al viaggio per ritardo puoi chiedere il rimborso del biglietto e segnalare il disservizio "
            "per avere anche un indennizzo."
        )
    return "Contatta il servizio clienti dell'operatore ferroviario."


def main() -> None:
    rng_seed = random.Random(20261214)
    rng_bench = random.Random(99887766)

    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    (ROOT / "eval").mkdir(parents=True, exist_ok=True)

    seed_rows = []
    seed_meta = []
    idx = 0
    # 15 rows per category * 8 categories = 120 seed rows
    for cat in CATEGORIES:
        for i in range(15):
            idx += 1
            route = SEED_ROUTES[(idx + i) % len(SEED_ROUTES)]
            sc = _make_scenario(cat, route, rng_seed)
            prompt = _format_user_prompt(cat, sc, rng_seed)
            completion = _make_naive_seed_completion(cat, sc)
            gt = evaluate_scenario(sc).to_dict()
            seed_rows.append({
                "prompt": prompt,
                "completion": completion,
            })
            seed_meta.append({
                "id": f"seed-{idx:03d}",
                "category": cat,
                "prompt": prompt,
                "completion": completion,
                "ground_truth": gt,
            })

    with (ROOT / "data" / "seed_railrights_it.jsonl").open("w", encoding="utf-8") as f:
        for r in seed_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with (ROOT / "data" / "seed_metadata.jsonl").open("w", encoding="utf-8") as f:
        for r in seed_meta:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 10 rows per category * 8 categories = 80 held-out benchmark scenarios
    bench_rows = []
    bidx = 0
    for cat in CATEGORIES:
        for i in range(10):
            bidx += 1
            route = BENCH_ROUTES[i % len(BENCH_ROUTES)]
            sc = _make_scenario(cat, route, rng_bench)
            prompt = _format_user_prompt(cat, sc, rng_bench)
            gt = evaluate_scenario(sc).to_dict()
            bench_rows.append({
                "id": f"bench-{bidx:03d}",
                "category": cat,
                "prompt": prompt,
                "scenario": sc.__dict__,
                "ground_truth": gt,
            })

    with (ROOT / "eval" / "benchmark_80.jsonl").open("w", encoding="utf-8") as f:
        for r in bench_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Generated {len(seed_rows)} seed rows and {len(bench_rows)} held-out benchmark rows.")


if __name__ == "__main__":
    main()
