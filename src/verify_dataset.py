"""Deterministic statutory & structural audit of Seed vs Adaption-Improved datasets.

Produces:
- `data/improved_railrights_it.jsonl`: unified, verified instruction-tuning dataset
  combining Adaption Adaptive Data output + Adaption Invent a Dataset output.
- `eval/dataset_audit_before_after.json`: quantitative Before vs After dataset audit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent

ARTICLE_RE = re.compile(r"\bart(?:icolo|\.)?\s*(12|18|19|20)\b", re.IGNORECASE)
CONCILIA_RE = re.compile(r"(conciliaweb|delibera\s*art|106/2018|autorit[aà]\s+di\s+regolazione)", re.IGNORECASE)
CASH_VS_VOUCHER_RE = re.compile(r"(denaro|bonifico|contanti|voucher|buono)", re.IGNORECASE)
DEADLINE_RE = re.compile(r"(1\s*mese|un\s*mese|30\s*giorni|trenta\s*giorni)", re.IGNORECASE)
ASSISTANCE_RE = re.compile(r"(pasti|bevande|hotel|albergo|pernottamento|assistenza)", re.IGNORECASE)
THRESHOLD_4_RE = re.compile(r"(4[,.]00|4\s*€|4\s*euro|quattro\s*euro|soglia\s+minima)", re.IGNORECASE)
STRIKE_NOT_FM_RE = re.compile(r"(non\s+[eè]\s+(considerat[oa]\s+)?(una\s+)?(causa\s+di\s+)?forza\s+maggiore|non\s+costituisce\s+forza\s+maggiore|non\s+esime|non\s+esonera|esclus[oa]\s+dalla\s+forza\s+maggiore|conserva\s+il\s+diritto|spetta\s+comunque)", re.IGNORECASE)
NO_DOUBLE_RE = re.compile(r"(non\s+(sono\s+)?cumulabil|non\s+pu[oò]\s+(essere\s+)?cumulat|alternativ|non\s+si\s+somma|o\s+l'uno\s+o\s+l'altro|solo\s+il\s+rimborso)", re.IGNORECASE)
PII_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def extract_prompt_completion(row: dict) -> tuple[str, str]:
    """Handle Adaption adapted ({prompt, enhanced_completion}), {prompt, completion}, and {messages}."""
    for comp_key in ("enhanced_completion", "final_completion"):
        if comp_key in row and row[comp_key]:
            p = row.get("enhanced_prompt") or row.get("final_prompt") or row.get("original_prompt") or row.get("prompt") or ""
            return str(p).strip(), str(row[comp_key]).strip()
    if "prompt" in row and "completion" in row:
        return str(row["prompt"]).strip(), str(row["completion"]).strip()
    if "messages" in row and isinstance(row["messages"], list):
        user_parts = [m.get("content", "") for m in row["messages"] if m.get("role") == "user"]
        asst_parts = [m.get("content", "") for m in row["messages"] if m.get("role") == "assistant"]
        return "\n".join(user_parts).strip(), "\n".join(asst_parts).strip()
    if "instruction" in row and "output" in row:
        return str(row["instruction"]).strip(), str(row["output"]).strip()
    # Fallback: look for first two string fields
    keys = [k for k, v in row.items() if isinstance(v, str) and len(v) > 10]
    if len(keys) >= 2:
        return row[keys[0]].strip(), row[keys[1]].strip()
    return "", ""


def check_category_compliance(category: str, completion: str, gt: dict) -> bool:
    """Deterministic legal compliance check on a paired scenario completion."""
    text = completion
    if category == "min_threshold_4eur":
        return bool(THRESHOLD_4_RE.search(text)) and bool(re.search(r"(0[,.]00|zero|nessun\s+indennizzo|non\s+(viene|sar[aà]|[eè])\s+(corrispost|pagat|erogat)|inferiore\s+a\s+4)", text, re.IGNORECASE))
    if category == "force_majeure_vs_assistance":
        has_no_cash = bool(re.search(r"(forza\s+maggiore|circostanze\s+straordinarie|art\.\s*19\(10\)|non\s+spetta\s+l'indennizzo|0%|esenta)", text, re.IGNORECASE))
        has_assist = bool(ASSISTANCE_RE.search(text)) and bool(re.search(r"(art\.\s*20|art\.\s*18|rimane|mantiene|obblig|spetta\s+comunque|non\s+esenta)", text, re.IGNORECASE))
        return has_no_cash and has_assist
    if category == "railway_staff_strike":
        pct = gt["statutory_compensation_pct"]
        return bool(STRIKE_NOT_FM_RE.search(text)) and (f"{pct}%" in text)
    if category == "delay_30_59_commercial":
        has_no_eu = bool(re.search(r"(nessun\s+indennizzo\s+(obbligatorio|minimo|di\s+legge)|non\s+prevede|0%|almeno\s+60\s+minuti|sotto\s+i\s+60)", text, re.IGNORECASE))
        return has_no_eu
    if category == "refund_vs_compensation":
        return bool(NO_DOUBLE_RE.search(text)) and bool(re.search(r"(100%|integrale|art\.\s*18)", text, re.IGNORECASE))
    if category == "missed_connection_tickets":
        return bool(re.search(r"(art\.\s*12|cumulativ|through[- ]?ticket|biglietti\s+separati)", text, re.IGNORECASE))
    if category in ("delay_60_119_cash", "delay_120_plus_cash"):
        pct = gt["statutory_compensation_pct"]
        eur_dot = f"{gt['statutory_cash_eur']:.2f}"
        eur_comma = eur_dot.replace(".", ",")
        return (f"{pct}%" in text) and (eur_dot in text or eur_comma in text)
    return True


def audit_rows(rows: list[tuple[str, str]], meta_by_prompt: dict[str, dict] | None = None) -> dict:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    article_hits = 0
    concilia_hits = 0
    cash_voucher_hits = 0
    deadline_hits = 0
    pii_hits = 0
    word_counts = []
    paired_checked = 0
    paired_passed = 0
    by_cat: dict[str, list[bool]] = {}

    for prompt, comp in rows:
        word_counts.append(len(comp.split()))
        if ARTICLE_RE.search(comp):
            article_hits += 1
        if CONCILIA_RE.search(comp):
            concilia_hits += 1
        if CASH_VS_VOUCHER_RE.search(comp):
            cash_voucher_hits += 1
        if DEADLINE_RE.search(comp):
            deadline_hits += 1
        if PII_RE.search(prompt) or PII_RE.search(comp):
            pii_hits += 1
        if meta_by_prompt and prompt in meta_by_prompt:
            m = meta_by_prompt[prompt]
            ok = check_category_compliance(m["category"], comp, m["ground_truth"])
            paired_checked += 1
            if ok:
                paired_passed += 1
            by_cat.setdefault(m["category"], []).append(ok)

    res = {
        "count": n,
        "article_citation_rate": round(article_hits / n, 4),
        "conciliaweb_guidance_rate": round(concilia_hits / n, 4),
        "cash_vs_voucher_rate": round(cash_voucher_hits / n, 4),
        "payment_deadline_rate": round(deadline_hits / n, 4),
        "median_completion_words": int(median(word_counts)),
        "pii_leak_count": pii_hits,
    }
    if paired_checked > 0:
        res["paired_legal_compliance_rate"] = round(paired_passed / paired_checked, 4)
        res["paired_legal_compliance_passed"] = paired_passed
        res["paired_legal_compliance_total"] = paired_checked
        res["by_category_compliance"] = {
            k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())
        }
    return res


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    seed_meta_rows = load_jsonl(ROOT / "data" / "seed_metadata.jsonl")
    meta_by_prompt = {r["prompt"].strip(): r for r in seed_meta_rows}

    seed_pairs = [extract_prompt_completion(r) for r in load_jsonl(ROOT / "data" / "seed_railrights_it.jsonl")]
    adapted_raw = load_jsonl(ROOT / "data" / "adaption_adapted_raw.jsonl")
    invented_raw = load_jsonl(ROOT / "data" / "adaption_invented_raw.jsonl")

    adapted_pairs = [extract_prompt_completion(r) for r in adapted_raw]
    adapted_pairs = [(p, c) for p, c in adapted_pairs if p and c]

    invented_pairs = [extract_prompt_completion(r) for r in invented_raw]
    invented_pairs = [(p, c) for p, c in invented_pairs if p and c]

    seed_audit = audit_rows(seed_pairs, meta_by_prompt)
    adapted_audit = audit_rows(adapted_pairs, meta_by_prompt)
    invented_audit = audit_rows(invented_pairs, None)

    # Merge into unified improved dataset (deduplicated by prompt, zero PII)
    seen: set[str] = set()
    improved_records = []
    for source, pairs in [("adaption_adaptive_data", adapted_pairs), ("adaption_invent_dataset", invented_pairs)]:
        for p, c in pairs:
            if p in seen or PII_RE.search(p) or PII_RE.search(c):
                continue
            seen.add(p)
            cat = meta_by_prompt[p]["category"] if p in meta_by_prompt else "invented_edge_case"
            improved_records.append({
                "prompt": p,
                "completion": c,
                "messages": [
                    {"role": "user", "content": p},
                    {"role": "assistant", "content": c},
                ],
                "source": source,
                "category": cat,
                "language": "it",
                "license": "CC-BY-4.0",
            })

    out_jsonl = ROOT / "data" / "improved_railrights_it.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in improved_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    combined_pairs = [(r["prompt"], r["completion"]) for r in improved_records]
    combined_audit = audit_rows(combined_pairs, meta_by_prompt)

    report = {
        "before_seed": seed_audit,
        "after_adaption_adapted": adapted_audit,
        "after_adaption_invented": invented_audit,
        "after_combined_improved": combined_audit,
    }
    report_path = ROOT / "eval" / "dataset_audit_before_after.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Wrote {len(improved_records)} unified improved rows to {out_jsonl}")


if __name__ == "__main__":
    main()
