"""Wait for Adaption Adapt + Invent jobs, fetch evaluations, and download JSONLs."""

from __future__ import annotations

import json
import os
import pathlib
import time

import adaption

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "data" / "adaption_run_state.json"


def load_client() -> adaption.Adaption:
    key = os.environ.get("ADAPTION_API_KEY") or pathlib.Path("/root/.config/adaptionlabs/api_key").read_text().strip()
    return adaption.Adaption(api_key=key)


def main() -> None:
    client = load_client()
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    targets = [
        ("adapted", state["adapted_dataset_id"]),
        ("invented", state["invented_dataset_id"]),
    ]

    done: set[str] = set()
    t0 = time.time()
    while len(done) < len(targets):
        for label, ds_id in targets:
            if label in done:
                continue
            st = client.datasets.get_status(ds_id)
            prog = getattr(st, "progress", None)
            print(f"[{int(time.time()-t0)}s] {label} ({ds_id}): status={st.status} progress={prog}", flush=True)
            if st.status in ("succeeded", "completed"):
                done.add(label)
                state[f"{label}_status"] = st.model_dump() if hasattr(st, "model_dump") else str(st)
                try:
                    ev = client.datasets.get_evaluation(ds_id)
                    state[f"{label}_evaluation"] = ev.model_dump() if hasattr(ev, "model_dump") else str(ev)
                    print(f"  -> {label} evaluation fetched.", flush=True)
                except Exception as e:
                    print(f"  -> {label} evaluation unavailable: {e}", flush=True)
                out_path = ROOT / "data" / f"adaption_{label}_raw.jsonl"
                dl = client.datasets.download(ds_id, file_format="jsonl")
                out_path.write_bytes(dl.read())
                print(f"  -> Downloaded {label} to {out_path} ({out_path.stat().st_size} bytes)", flush=True)
                STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            elif st.status in ("failed", "cancelled", "error"):
                raise RuntimeError(f"Adaption job {label} ({ds_id}) ended with status={st.status}: {st}")
        if len(done) < len(targets):
            time.sleep(20)

    print("ALL ADAPTION DATASETS COLLECTED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()
