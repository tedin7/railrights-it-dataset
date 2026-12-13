"""Run the Adaption Labs Adaptive Data + Invent a Dataset pipeline for RailRights-IT.

Usage:
  .venv/bin/python src/run_adaption_pipeline.py --estimate-only
  .venv/bin/python src/run_adaption_pipeline.py --execute
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
from datetime import datetime, timezone

import adaption

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "data" / "adaption_run_state.json"

ADAPT_UNIVERSAL_PROMPT = """Sei un assistente legale specializzato in diritti dei passeggeri ferroviari in Italia e nell'Unione Europea, basato esclusivamente su fonti normative pubbliche: Regolamento (UE) 2021/782 (in vigore dal 7 giugno 2023) e Delibera ART n. 106/2018.

Rispondi sempre in italiano chiaro, strutturato e accurato, applicando RIGOROSAMENTE queste regole di legge senza mai inventare eccezioni:
1. Indennizzo minimo di legge (Art. 19(1)): 25% del prezzo del biglietto per ritardi tra 60 e 119 minuti (Art. 19(1)(a)); 50% per ritardi pari o superiori a 120 minuti (Art. 19(1)(b)). Calcola sempre l'importo esatto in euro.
2. Soglia minima di 4 euro (Art. 19(8)): se l'indennizzo calcolato (25% o 50%) e inferiore a 4,00 euro, l'importo dovuto per legge e 0,00 euro (non viene corrisposto).
3. Ritardi tra 30 e 59 minuti: NESSUN indennizzo obbligatorio in denaro ai sensi dell'Art. 19(1) UE. Distingui chiaramente l'eventuale bonus commerciale volontario (es. 25% su Trenitalia Frecce o Italo) dai diritti di legge UE; sui treni regionali non esiste questo bonus.
4. Forza maggiore / circostanze straordinarie (Art. 19(10)): eventi meteo estremi, calamita naturali o persone non autorizzate sui binari esentano l'impresa SOLO dall'indennizzo in denaro (0%), MA NON esentano MAI dai diritti di rimborso/riprotezione (Art. 18) ne dall'assistenza (Art. 20: pasti, bevande e hotel fino a 3 notti se bloccati).
5. Sciopero del personale ferroviario (Art. 19(10)): lo sciopero del personale della stessa impresa ferroviaria NON e mai forza maggiore. Il passeggero conserva integralmente il diritto all'indennizzo (25% o 50% in denaro), oltre ad Art. 18 e Art. 20.
6. Biglietto cumulativo vs biglietti separati (Art. 12): un unico biglietto cumulativo (through-ticket) copre la coincidenza persa (riprotezione, assistenza e indennizzo sul ritardo finale). Biglietti separati su contratti distinti non godono della tutela through-ticket dell'Art. 12 se la prima tratta ha ritardo inferiore a 60 minuti.
7. Rinuncia al viaggio per ritardo previsto >=60 min (Art. 18(1)(a)): da diritto al rimborso integrale (100%) del biglietto, NON cumulabile con l'indennizzo Art. 19 per la stessa tratta non percorsa.
8. Modalita e tempi di pagamento + conciliazione: pagamento entro 1 mese dalla richiesta (Art. 19(5)); diritto al pagamento in denaro/bonifico su richiesta, il voucher non e obbligatorio (Art. 19(6)); in caso di mancata o insoddisfacente risposta entro 30 giorni, ricorso gratuito su ConciliaWeb dell'Autorita di Regolazione dei Trasporti (ART Delibera 106/2018).

Struttura ogni risposta con:
- **Esito sintetico** (percentuale, importo esatto in euro, diritto a denaro vs voucher, assistenza Art. 20)
- **Base normativa** (articoli esatti del Regolamento UE 2021/782 e Delibera ART 106/2018)
- **Passi pratici** (reclamo, scadenza 1 mese, ConciliaWeb ART)."""

INVENT_DATASET_PROMPT = """Genera coppie istruzione-risposta in italiano di altissima qualita per un assistente sui diritti dei passeggeri ferroviari in Italia regolati dal Regolamento (UE) 2021/782 (in vigore dal 7 giugno 2023) e dalla Delibera ART n. 106/2018.

Copri scenari realistici e casi limite su Trenitalia (Frecce, Intercity, Regionale), Italo, Trenord e treni EuroCity transfrontalieri:
- Ritardi 60-119 min (25% Art. 19(1)(a)) e >=120 min (50% Art. 19(1)(b)) con calcolo esatto in euro
- Soglia minima dei 4 euro (Art. 19(8)) su biglietti regionali a basso costo
- Ritardi 30-59 min: distinzione netta tra 0% UE e bonus commerciale 25% solo su Frecce/Italo
- Forza maggiore (Art. 19(10): meteo estremo, terzi sui binari): esenzione solo per indennizzo in denaro, MA obbligo intatto di pasti/hotel (Art. 20) e rimborso/riprotezione (Art. 18)
- Sciopero del personale ferroviario: ESPLICITAMENTE escluso dalla forza maggiore (Art. 19(10)), pieno diritto a indennizzo in denaro
- Biglietto cumulativo through-ticket vs biglietti separati (Art. 12)
- Rinuncia al viaggio con rimborso 100% (Art. 18(1)(a)) senza doppio indennizzo Art. 19
- Diritto al denaro invece del voucher (Art. 19(6)), pagamento entro 1 mese (Art. 19(5)), reclamo gratuito ConciliaWeb ART (Delibera 106/2018)
- Diritti dei passeggeri con disabilita o mobilita ridotta (PRM), trasporto biciclette e abbonamenti pendolari.

Ogni risposta deve essere in italiano naturale, precisa nei calcoli, citare gli articoli esatti e fornire passi operativi chiari."""


def load_client() -> adaption.Adaption:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        key = pathlib.Path("/root/.config/adaptionlabs/api_key").read_text().strip()
    return adaption.Adaption(api_key=key)


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--invent-rows", type=int, default=150)
    args = parser.parse_args()

    client = load_client()
    state = load_state()

    # Step 1: Upload seed dataset if not yet uploaded
    if "seed_dataset_id" not in state:
        seed_path = ROOT / "data" / "seed_railrights_it.jsonl"
        print(f"Uploading seed dataset {seed_path}...")
        up = client.datasets.upload_file(
            str(seed_path),
            name="railrights_it_seed_120_v1",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        state["seed_dataset_id"] = up.dataset_id
        state["seed_uploaded_at"] = datetime.now(timezone.utc).isoformat()
        save_state(state)
        print("Uploaded seed_dataset_id:", up.dataset_id)
    else:
        print("Reusing existing seed_dataset_id:", state["seed_dataset_id"])

    seed_id = state["seed_dataset_id"]

    # Wait for uploaded seed to be ready before estimating adapt
    seed_status = client.datasets.wait_for_completion(seed_id, initial_interval=2.0, max_interval=10.0, timeout=300.0)
    print("Seed status:", seed_status.status)

    # Step 2: Estimate Adapt
    adapt_est = client.datasets.adapt(
        seed_id,
        column_mapping={
            "prompt": "prompt",
            "completion": "completion",
        },
        brand_controls={
            "blueprint": ADAPT_UNIVERSAL_PROMPT,
            "hallucination_mitigation": True,
            "length": "detailed",
        },
        recipe_specification={
            "version": "1.0",
            "recipes": {
                "prompt_rephrase": False,
                "deduplication": True,
                "reasoning_traces": False,
            },
        },
        training_type="instruction_dataset",
        job_specification={"max_rows": 120},
        estimate=True,
    )
    print("ADAPT ESTIMATE:", adapt_est.model_dump() if hasattr(adapt_est, "model_dump") else adapt_est)

    # Step 3: Estimate Invent
    invent_est = client.datasets.invent(
        name="railrights_it_invented_150_v1",
        training_type="instruction_dataset",
        domains=["legal", "transportation"],
        subdomains=["legal.consumer_law", "transportation.rail"],
        rows=args.invent_rows,
        dataset_prompt=INVENT_DATASET_PROMPT,
        estimate=True,
    )
    print("INVENT ESTIMATE:", invent_est.model_dump() if hasattr(invent_est, "model_dump") else invent_est)

    if args.estimate_only and not args.execute:
        return

    if not args.execute:
        print("Pass --execute to run Adapt and Invent jobs.")
        return

    # Execute Adapt
    if "adapted_dataset_id" not in state:
        print("Starting Adaption Adaptive Data job...")
        adapt_res = client.datasets.adapt(
            seed_id,
            column_mapping={
                "prompt": "prompt",
                "completion": "completion",
            },
            brand_controls={
                "blueprint": ADAPT_UNIVERSAL_PROMPT,
                "hallucination_mitigation": True,
                "length": "detailed",
            },
            recipe_specification={
                "version": "1.0",
                "recipes": {
                    "prompt_rephrase": False,
                    "deduplication": True,
                    "reasoning_traces": False,
                },
            },
            training_type="instruction_dataset",
            job_specification={"max_rows": 120},
            estimate=False,
        )
        print("ADAPT STARTED:", adapt_res.model_dump() if hasattr(adapt_res, "model_dump") else adapt_res)
        state["adapted_dataset_id"] = getattr(adapt_res, "dataset_id", None) or getattr(adapt_res, "output_dataset_id", None) or seed_id
        state["adapt_response"] = adapt_res.model_dump() if hasattr(adapt_res, "model_dump") else str(adapt_res)
        save_state(state)

    # Execute Invent
    if "invented_dataset_id" not in state:
        print(f"Starting Adaption Invent a Dataset job ({args.invent_rows} rows)...")
        inv_res = client.datasets.invent(
            name="railrights_it_invented_150_v1",
            training_type="instruction_dataset",
            domains=["legal", "transportation"],
            subdomains=["legal.consumer_law", "transportation.rail"],
            rows=args.invent_rows,
            dataset_prompt=INVENT_DATASET_PROMPT,
            estimate=False,
        )
        print("INVENT STARTED:", inv_res.model_dump() if hasattr(inv_res, "model_dump") else inv_res)
        state["invented_dataset_id"] = getattr(inv_res, "dataset_id", None) or getattr(inv_res, "id", None)
        state["invent_response"] = inv_res.model_dump() if hasattr(inv_res, "model_dump") else str(inv_res)
        save_state(state)

    # Wait for both to finish
    for label, key in [("adapted", "adapted_dataset_id"), ("invented", "invented_dataset_id")]:
        ds_id = state[key]
        print(f"Waiting for {label} dataset {ds_id}...")
        st = client.datasets.wait_for_completion(ds_id, initial_interval=5.0, max_interval=20.0, timeout=1800.0)
        print(f"{label} final status:", st.status)
        state[f"{label}_status"] = st.model_dump() if hasattr(st, "model_dump") else str(st)
        save_state(state)

        # Fetch evaluation
        try:
            ev = client.datasets.get_evaluation(ds_id)
            state[f"{label}_evaluation"] = ev.model_dump() if hasattr(ev, "model_dump") else str(ev)
            save_state(state)
            print(f"{label} evaluation fetched.")
        except Exception as e:
            print(f"{label} evaluation error:", e)

        # Download JSONL
        out_path = ROOT / "data" / f"adaption_{label}_raw.jsonl"
        dl = client.datasets.download(ds_id, file_format="jsonl")
        out_path.write_bytes(dl.read())
        print(f"Downloaded {label} to {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
