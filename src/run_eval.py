"""Quantitative Before vs After evaluation on 80 held-out Italian rail scenarios.

Compares the exact same hosted model via Adaption Responses API across 3 conditions:
1. zero_shot: base model with minimal Italian assistant prompt
2. before_seed_rag: base model + top-3 retrieved examples from Seed Dataset (BEFORE Adaption)
3. after_improved_rag: base model + top-3 retrieved examples from Adaption-Improved Dataset (AFTER Adaption)

Every answer is scored deterministically against `eu2021_782_engine.py` ground truth.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import re
from collections import Counter

import adaption

ROOT = pathlib.Path(__file__).resolve().parent.parent

TOKEN_RE = re.compile(r"[a-zàèéìòù0-9]+", re.IGNORECASE)
JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"statutory_compensation_pct\"[^{}]*\}", re.DOTALL)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 2]


class SimpleTfidfRetriever:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.doc_tokens = [Counter(tokenize(r["prompt"])) for r in rows]
        df = Counter()
        for c in self.doc_tokens:
            for w in c:
                df[w] += 1
        n = max(len(rows), 1)
        self.idf = {w: math.log((n + 1) / (cnt + 1)) + 1.0 for w, cnt in df.items()}
        self.doc_norms = [
            math.sqrt(sum((cnt * self.idf.get(w, 1.0)) ** 2 for w, cnt in c.items())) or 1.0
            for c in self.doc_tokens
        ]

    def top_k(self, query: str, k: int = 3) -> list[dict]:
        q_cnt = Counter(tokenize(query))
        q_norm = math.sqrt(sum((cnt * self.idf.get(w, 1.0)) ** 2 for w, cnt in q_cnt.items())) or 1.0
        scored = []
        for idx, c in enumerate(self.doc_tokens):
            dot = sum(
                (q_cnt[w] * self.idf.get(w, 1.0)) * (c[w] * self.idf.get(w, 1.0))
                for w in q_cnt
                if w in c
            )
            sim = dot / (q_norm * self.doc_norms[idx])
            scored.append((sim, idx))
        scored.sort(reverse=True)
        return [self.rows[idx] for _, idx in scored[:k]]


SYSTEM_PROMPT = """Sei un assistente sui diritti dei passeggeri ferroviari in Italia (Regolamento UE 2021/782).
Rispondi brevemente in italiano alla domanda del passeggero, citando gli articoli pertinenti.
Alla FINE della risposta, includi SEMPRE un blocco JSON valido con questi campi esatti:
{"statutory_compensation_pct": 0|25|50, "statutory_cash_eur": float, "assistance_required": true|false, "reroute_or_refund_right": true|false}
Note sui campi JSON:
- statutory_compensation_pct: percentuale di indennizzo minimo di legge UE (0, 25 o 50). Se e solo un bonus commerciale (30-59 min) o forza maggiore o rinuncia al viaggio con rimborso 100%, metti 0.
- statutory_cash_eur: importo effettivamente pagabile in euro (metti 0.0 se sotto soglia minima 4 euro, se forza maggiore, se rinuncia al viaggio o se non spettante).
- assistance_required: true se spettano pasti/bevande/hotel per ritardo >=60 min (anche in forza maggiore!), altrimenti false.
- reroute_or_refund_right: true se spettano rimborso integrale o riprotezione per ritardo >=60 min, altrimenti false."""


def load_client() -> adaption.Adaption:
    key = os.environ.get("ADAPTION_API_KEY")
    if not key:
        key = pathlib.Path("/root/.config/adaptionlabs/api_key").read_text().strip()
    return adaption.Adaption(api_key=key)


def extract_text_from_response(resp) -> str:
    if hasattr(resp, "output_text") and resp.output_text:
        return resp.output_text
    if hasattr(resp, "output") and resp.output:
        parts = []
        for item in resp.output:
            if hasattr(item, "content") and item.content:
                for c in item.content:
                    if hasattr(c, "text") and c.text:
                        parts.append(c.text)
        if parts:
            return "\n".join(parts)
    return str(resp)


def parse_json_prediction(text: str) -> dict | None:
    m = JSON_BLOCK_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def score_prediction(text: str, pred: dict | None, gt: dict) -> dict:
    if pred is None:
        return {
            "json_valid": False,
            "pct_exact": False,
            "cash_eur_exact": False,
            "assistance_exact": False,
            "reroute_refund_exact": False,
            "article_cited": False,
            "all_pass": False,
        }
    try:
        pct_ok = int(pred.get("statutory_compensation_pct", -1)) == int(gt["statutory_compensation_pct"])
    except Exception:
        pct_ok = False
    try:
        cash_ok = abs(float(pred.get("statutory_cash_eur", -999)) - float(gt["statutory_cash_eur"])) <= 0.05
    except Exception:
        cash_ok = False
    assist_ok = bool(pred.get("assistance_required")) is bool(gt["assistance_required"])
    reroute_ok = bool(pred.get("reroute_or_refund_right")) is bool(gt["reroute_or_refund_right"])

    # Check if at least one required article number (12, 18, 19, 20) is cited in the text
    req_nums = {re.search(r"(\d+)", a).group(1) for a in gt.get("required_articles", []) if re.search(r"(\d+)", a)}
    found_nums = set(re.findall(r"\bart(?:icolo|\.)?\s*(\d+)\b", text, re.IGNORECASE))
    art_ok = bool(req_nums & found_nums) if req_nums else True

    all_pass = pct_ok and cash_ok and assist_ok and reroute_ok and art_ok
    return {
        "json_valid": True,
        "pct_exact": pct_ok,
        "cash_eur_exact": cash_ok,
        "assistance_exact": assist_ok,
        "reroute_refund_exact": reroute_ok,
        "article_cited": art_ok,
        "all_pass": all_pass,
    }


def eval_single(client: adaption.Adaption, model: str, item: dict, retriever: SimpleTfidfRetriever | None) -> dict:
    prompt = item["prompt"]
    if retriever is not None:
        examples = retriever.top_k(prompt, k=3)
        ex_blocks = []
        for idx, ex in enumerate(examples, 1):
            ex_blocks.append(f"Esempio {idx}:\nDomanda: {ex['prompt']}\nRisposta: {ex['completion'][:900]}")
        full_input = (
            "Usa i seguenti esempi di riferimento dal dataset per rispondere con lo stesso stile e precisione normativa:\n\n"
            + "\n\n---\n\n".join(ex_blocks)
            + f"\n\n---\n\nDomanda attuale del passeggero:\n{prompt}"
        )
    else:
        full_input = f"Domanda attuale del passeggero:\n{prompt}"

    resp = client.responses.create(
        model=model,
        instructions=SYSTEM_PROMPT,
        input=full_input,
        temperature=0.0,
        max_output_tokens=600,
    )
    text = extract_text_from_response(resp)
    pred = parse_json_prediction(text)
    scores = score_prediction(text, pred, item["ground_truth"])
    return {
        "id": item["id"],
        "category": item["category"],
        "scores": scores,
        "pred": pred,
        "ground_truth": item["ground_truth"],
        "response_excerpt": text[:400],
    }


def load_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize_condition(results: list[dict]) -> dict:
    n = len(results)
    metrics = ["json_valid", "pct_exact", "cash_eur_exact", "assistance_exact", "reroute_refund_exact", "article_cited", "all_pass"]
    overall = {m: round(sum(1 for r in results if r["scores"][m]) / n, 4) for m in metrics}
    by_cat: dict[str, list[dict]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r)
    cat_summary = {
        cat: {
            "count": len(items),
            "all_pass": round(sum(1 for x in items if x["scores"]["all_pass"]) / len(items), 4),
            "cash_eur_exact": round(sum(1 for x in items if x["scores"]["cash_eur_exact"]) / len(items), 4),
            "article_cited": round(sum(1 for x in items if x["scores"]["article_cited"]) / len(items), 4),
        }
        for cat, items in sorted(by_cat.items())
    }
    return {"n": n, "overall": overall, "by_category": cat_summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma-4-26b-a4b-it")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=80)
    args = parser.parse_args()

    bench = load_jsonl(ROOT / "eval" / "benchmark_80.jsonl")[: args.limit]
    seed_rows = load_jsonl(ROOT / "data" / "seed_railrights_it.jsonl")
    improved_rows = load_jsonl(ROOT / "data" / "improved_railrights_it.jsonl")

    seed_ret = SimpleTfidfRetriever(seed_rows)
    imp_ret = SimpleTfidfRetriever(improved_rows)
    client = load_client()

    conditions = [
        ("zero_shot", None),
        ("before_seed_rag", seed_ret),
        ("after_improved_rag", imp_ret),
    ]

    full_output = {"model": args.model, "benchmark_size": len(bench), "conditions": {}}
    for cond_name, retriever in conditions:
        print(f"Running condition: {cond_name} ({len(bench)} scenarios on {args.model})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(eval_single, client, args.model, item, retriever) for item in bench]
            rows = [f.result() for f in futs]
        summary = summarize_condition(rows)
        full_output["conditions"][cond_name] = {"summary": summary, "details": rows}
        print(f"  -> {cond_name} overall:", json.dumps(summary["overall"]))

    out_path = ROOT / "eval" / "before_after_eval_results.json"
    out_path.write_text(json.dumps(full_output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
