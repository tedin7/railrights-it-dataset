"""Package evaluation summaries and side-by-side Seed vs Adaption examples for demo/index.html."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    audit = json.loads((ROOT / "eval" / "dataset_audit_before_after.json").read_text(encoding="utf-8"))
    eval_res = json.loads((ROOT / "eval" / "before_after_eval_results.json").read_text(encoding="utf-8"))
    seed_meta = load_jsonl(ROOT / "data" / "seed_metadata.jsonl")
    improved = load_jsonl(ROOT / "data" / "improved_railrights_it.jsonl")

    imp_by_prompt = {r["prompt"].strip(): r["completion"] for r in improved}
    side_by_side = []
    seen_cats: dict[str, int] = {}
    for row in seed_meta:
        cat = row["category"]
        p = row["prompt"].strip()
        if seen_cats.get(cat, 0) >= 2:
            continue
        if p in imp_by_prompt:
            seen_cats[cat] = seen_cats.get(cat, 0) + 1
            side_by_side.append({
                "category": cat,
                "prompt": p,
                "before": row["completion"],
                "after": imp_by_prompt[p],
            })

    demo_data = {
        "model": eval_res["model"],
        "benchmark_size": eval_res["benchmark_size"],
        "improved_count": len(improved),
        "dataset_audit": audit,
        "eval_summary": {
            k: v["summary"] for k, v in eval_res["conditions"].items()
        },
        "side_by_side": side_by_side,
    }
    out = ROOT / "demo" / "demo_data.json"
    out.write_text(json.dumps(demo_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out} ({len(side_by_side)} side-by-side examples)")


if __name__ == "__main__":
    main()
