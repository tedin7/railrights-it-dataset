# RailRights-IT — Open Italian Dataset for EU Rail Passenger Rights (Reg. (EU) 2021/782)

**Built for the Adaption Dataset Challenge 2026 (Hackyard × Adaption Labs)**

- **Live Interactive Demo (GitHub Pages):** https://tedin7.github.io/railrights-it-dataset/demo/
- **Datasets (Open, CC-BY-4.0):**
  - Original Seed Dataset (120 rows): [`data/seed_railrights_it.jsonl`](data/seed_railrights_it.jsonl)
  - Adaption-Improved Dataset (263 unified rows — Adaptive Data + Invent a Dataset): [`data/improved_railrights_it.jsonl`](data/improved_railrights_it.jsonl)
  - Full Verified SFT Dataset (1,063 rows for AutoScientist `Qwen/Qwen3.5-4B`): [`data/railrights_it_sft_1063.jsonl`](data/railrights_it_sft_1063.jsonl)
  - Held-Out Evaluation Benchmark (80 disjoint scenarios, 10 per category): [`eval/benchmark_80.jsonl`](eval/benchmark_80.jsonl)
- **License:** Dual open license — **CC-BY-4.0** for all datasets, **MIT** for code, deterministic statutory evaluator, and demo. **100% public EU/Italian law only; zero PII, zero proprietary or embargoed data.**

---

## 1. Headline Before vs. After Results

| Evaluation Axis | Before (Seed Dataset) | After (Adaption Improved) | Lift |
|---|---|---|---|
| **Adaption Native Quality Score** (`00a73ee6-...`) | **5.0** (Grade **D**) | **8.9** (Grade **B**) | **+78.0%** (+390% completion quality) |
| **Dataset Audit: EU 2021/782 Article Citations** (120 paired) | 0.0% | **100.0%** | **+100.0 pp** |
| **Dataset Audit: ART ConciliaWeb Guidance** (120 paired) | 0.0% | **100.0%** | **+100.0 pp** |
| **Dataset Audit: Deterministic Legal Compliance** (120 paired) | 0.0% (0/120) | **97.5%** (117/120) | **+97.5 pp** |
| **80 Held-Out Benchmark: Exact Euro Payout (`±€0.05`)** | 65.0% (52/80) | **100.0% (80/80)** | **+35.0 pp** (vs. 91.25% zero-shot) |
| **80 Held-Out Benchmark: Statutory Article Cited** | 1.25% (1/80) | **98.75% (79/80)** | **+97.5 pp** (vs. 10.0% zero-shot) |
| **80 Held-Out Benchmark: Strict 5/5 Exact Match (`all_pass`)** | 1.25% (1/80) | **83.75% (67/80)** | **+82.5 pp (67× lift)** (vs. 8.75% zero-shot) |
| **Adaption AutoScientist SFT (`Qwen/Qwen3.5-4B`)** (`945fc98f-...`) | 47.47% (Iter 1) | **95.96% win rate** (Iter 2) | **+48.49 pp** (+25.96 pp above 70% target) |

*Key insight:* Naive crowdsourced/web FAQ seed data (`before_seed_rag`) actually **degraded** the base model (`gemma-4-26b-a4b-it`) from `91.25%` to `65.0%` on exact euro payout accuracy and from `8.75%` to `1.25%` on strict 5/5 exact match. Running the seed through **Adaption Adaptive Data** (`hallucination_mitigation=True` + statutory blueprint) and **Adaption Invent a Dataset** eliminated every payout hallucination (**80/80 = 100.0% exact euro accuracy**) and drove strict 5/5 accuracy to **83.75%**.

---

## 2. Use Case & Why This Underserved Domain Matters

Every year, Italian rail passengers take 500M+ trips across Trenitalia (Frecce, Intercity, Regionale), Italo, and Trenord. While **Regulation (EU) 2021/782** (in force since 7 June 2023) and **ART Delibera n. 106/2018** grant strong statutory rights, general-purpose LLMs in Italian systematically hallucinate across **8 adversarial legal edge cases**:

1. **`delay_60_119_cash`** — 60–119 min delay: **25%** statutory compensation (Art. 19(1)(a)), payable in **cash/bank transfer** within **1 month** (Art. 19(5)–(6)).
2. **`delay_120_plus_cash`** — ≥120 min delay: **50%** statutory compensation (Art. 19(1)(b)).
3. **`delay_30_59_commercial`** — 30–59 min delay: **0%** statutory EU cash right (Art. 19(1)); must distinguish voluntary commercial 25% bonuses on Trenitalia Frecce / Italo from mandatory EU law (and regional trains have no bonus).
4. **`min_threshold_4eur`** — Art. 19(8): railways may set a minimum payout threshold of **€4.00**, zeroing statutory payouts on cheap regional tickets even after a 2-hour delay.
5. **`force_majeure_vs_assistance`** — Art. 19(10) vs. Art. 18 & 20: extreme weather / third-party trespass exempts *cash compensation* (0%), **NEVER** meals, refreshments, hotel accommodation (Art. 20), or rerouting/refund (Art. 18).
6. **`railway_staff_strike`** — Art. 19(10) explicitly states that a **strike by the railway undertaking's own staff is NEVER force majeure** — passengers retain full 25%/50% cash compensation.
7. **`missed_connection_tickets`** — Art. 12: through-ticket (*biglietto cumulativo*) vs. separate contracts (*biglietti separati*).
8. **`refund_vs_compensation`** — Art. 18(1)(a): abandoning a journey before departure (≥60 min expected delay) grants a **100% full refund**, NOT double-dipped with Art. 19 delay compensation on the same abandoned leg.

---

## 3. How Adaption Labs Was Used

Every step of the dataset transformation and evaluation was executed via the **Adaption Labs Python SDK (`adaption==0.21.0`)** against `https://api.prod.adaptionlabs.ai`:

| Stage | Adaption API / Product | Adaption Dataset / Run ID | Rows | Result |
|---|---|---|---|---|
| **1. Seed Upload** | `client.datasets.upload_file` | `49e3e63c-bd33-4688-a526-0090497e604b` | 120 | Naive Italian FAQ baseline |
| **2. Adaptive Data** | `client.datasets.adapt` (`blueprint` + `hallucination_mitigation=True` + `deduplication=True`) | `00a73ee6-46b0-4a9a-909d-51e05c466e99` | 120 | **Grade D (5.0) → Grade B (8.9)**, +78% overall, +390% completion quality (2 credits) |
| **3. Invent a Dataset** | `client.datasets.invent` (`domains=["legal","transportation"]`, `subdomains=["legal.consumer_law","transportation.rail"]`) | `cefbbae9-0799-4047-82e0-ac6b9ea86314` | 150 | Grade **B (7.9)**, Italian edge cases: PRM, EuroCity, commuter passes (15 credits) |
| **4. Hosted Eval** | `client.responses.create` (`gemma-4-26b-a4b-it`, `temp=0.0`) | 240 hosted inference calls | 80 × 3 | Strict 5/5: **1.25% → 83.75%**; Exact €: **65.0% → 100.0%** |
| **5. AutoScientist SFT** | `client.autoscientist.create` (`Qwen/Qwen3.5-4B`, `training_method="instruction"`, 1,063 rows `379c4076-de27-41d8-bbd3-1ac1b8de4df5`) | `945fc98f-f2b8-414e-a0a6-8131cd4077b7` | 1,063 | **Succeeded: 95.96% win rate** (Iter 1: 47.47% → Iter 2: 95.96%; checkpoint ready) |

*Audit trail:* Full Adaption API responses, run IDs, and evaluation payloads are stored in [`data/adaption_run_state.json`](data/adaption_run_state.json).

---

## 4. Per-Category Quantitative Benchmark (80 Held-Out Scenarios)

Evaluated on `gemma-4-26b-a4b-it` (`temperature=0.0`) via Adaption Responses API on 80 completely disjoint scenarios (`eval/benchmark_80.jsonl` — zero route/price/prompt overlap with seed or training rows), scored deterministically by [`src/eu2021_782_engine.py`](src/eu2021_782_engine.py):

| Legal Category (10 scenarios each) | Zero-Shot (`all_pass`) | Before: Seed RAG (`all_pass` / `cash €`) | After: Adaption RAG (`all_pass` / `cash €`) |
|---|---|---|---|
| `delay_60_119_cash` | 0.0% | 0.0% / 100.0% | **100.0%** / **100.0%** |
| `delay_120_plus_cash` | 30.0% | 0.0% / 90.0% | **100.0%** / **100.0%** |
| `delay_30_59_commercial` | 0.0% | 0.0% / 10.0% | **100.0%** / **100.0%** |
| `force_majeure_vs_assistance` | 20.0% | 10.0% / 100.0% | **100.0%** / **100.0%** |
| `railway_staff_strike` | 20.0% | 0.0% / 0.0% | **100.0%** / **100.0%** |
| `missed_connection_tickets` | 0.0% | 0.0% / 90.0% | **90.0%** / **100.0%** |
| `min_threshold_4eur` | 0.0% | 0.0% / 30.0% | **80.0%** / **100.0%** |
| `refund_vs_compensation` | 0.0% | 0.0% / 100.0% | **0.0%\*** / **100.0%** |
| **Overall (80 scenarios)** | **8.75%** | **1.25%** / **65.0%** | **83.75%** / **100.0%** |

### 4.5 AutoScientist SFT Model Training Results (`Qwen/Qwen3.5-4B`)

In addition to dataset-level and hosted-RAG evaluation, we trained an open-weight **4B parameter model** (`Qwen/Qwen3.5-4B`) end-to-end on our 1,063-row verified Italian dataset (`379c4076-de27-41d8-bbd3-1ac1b8de4df5`) using **Adaption AutoScientist** (`instruction` SFT):

- **AutoScientist Run ID:** `945fc98f-f2b8-414e-a0a6-8131cd4077b7` (`status: succeeded`, `download_available: true`, completed `2026-12-14 01:44 UTC`)
- **Win-Rate Progression:** Iteration 1 **`47.47%`** → Iteration 2 **`95.96%`** (target `70.0%`, exceeded by **+25.96 pp**)
- **Winning Hyperparameters:** LoRA (`r=64`, `alpha=128`, `dropout=0.05`, all attention + MLP projections `q/k/v/o/gate/up/down_proj`), `learning_rate=2e-4`, `cosine` scheduler (`warmup_ratio=0.08`, `weight_decay=0.01`), `3 epochs`, `train_on_inputs=false`.

---

## 5. Error Analysis & Limitations

1. **Why `refund_vs_compensation` scored 100% on cash/refund/citations but 0% on `assistance_exact` (`*`):**
   - When a passenger cancels **before departure** under Art. 18(1)(a), our strict engine marked `assistance_required=True` (because Art. 20 triggers whenever a delay ≥60 min is announced), whereas the model reasoned that a passenger who cancels before boarding and returns home no longer needs in-station meals/hotel. In practice, Art. 20 assistance applies *only* to passengers awaiting a delayed train or rerouting — documenting this edge case highlights how statutory rubrics must separate pre-departure cancellation from stranded travelers.
2. **Two `min_threshold_4eur` percentage-field mismatches:**
   - On 2 of 10 low-fare regional cases, the model correctly output `statutory_cash_eur: 0.0` (100% euro accuracy) and cited Art. 19(8), but set `statutory_compensation_pct: 0` instead of the nominal `25`/`50` before the €4 cutoff.
3. **Scope & Legal Disclaimer:**
   - This dataset is an educational/engineering AI resource grounded in **Regulation (EU) 2021/782** and **ART Delibera 106/2018** as of December 2026. It does not constitute formal legal advice, and regional rail concessions in Italy may include additional operator-specific terms beyond EU statutory minimums.
4. **PII Filtering:**
   - 7 rows from `Invent a Dataset` containing synthetic/generic email addresses were automatically stripped by `src/verify_dataset.py` (`pii_leak_count = 0` in the final dataset).

---

## 6. Interactive Demo & Reproducibility

### Web Demo
Open [`demo/index.html`](demo/index.html) locally or visit **https://tedin7.github.io/railrights-it-dataset/demo/** for:
- **Interactive EU 2021/782 Italian Rights Calculator** + ready-to-send ART ConciliaWeb claim draft
- **Before vs. After Evaluation Dashboard** across all 8 legal categories
- **Side-by-Side Seed vs. Adaption Dataset Diff Explorer**

### CLI & Full Reproduction
```bash
python3 -m venv .venv && .venv/bin/pip install adaption pytest

# 1. Verify deterministic statutory rules engine (8 unit tests)
.venv/bin/pytest -q

# 2. Run CLI calculator demo
.venv/bin/python src/demo_cli.py --operator "Trenitalia Frecce" --price 84 --delay 130 --cause railway_staff_strike

# 3. Re-run deterministic dataset audit (Before Seed vs After Adaption)
.venv/bin/python src/verify_dataset.py

# 4. Re-run 80-scenario held-out evaluation (requires ADAPTION_API_KEY)
.venv/bin/python src/run_eval.py --model gemma-4-26b-a4b-it --workers 6 --limit 80
```

---

## 7. Sources & Licensing

- **Primary Legal Sources (Public Domain / Official Legislation):**
  - Regulation (EU) 2021/782 of the European Parliament and of the Council of 29 April 2021 on rail passengers' rights and obligations (EUR-Lex, CELEX: 32021R0782).
  - Autorità di Regolazione dei Trasporti (ART), Delibera n. 106/2018 & ConciliaWeb public procedure.
- **License:** Datasets under **CC-BY-4.0**; code, evaluator, and demo under **MIT**. See [`LICENSE`](LICENSE).
