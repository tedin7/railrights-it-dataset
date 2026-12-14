"""Wait for AutoScientist SFT run to complete and persist full results to adaption_run_state.json."""

from __future__ import annotations

import json
import os
import pathlib
import time

import adaption

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "data" / "adaption_run_state.json"


def main() -> None:
    key = os.environ.get("ADAPTION_API_KEY") or pathlib.Path("/root/.config/adaptionlabs/api_key").read_text().strip()
    client = adaption.Adaption(api_key=key)
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    run_id = state["autoscientist_run_id"]
    t0 = time.time()

    while True:
        run = client.autoscientist.get(run_id)
        d = run.model_dump() if hasattr(run, "model_dump") else str(run)
        status = getattr(run, "status", None)
        iters = getattr(run, "iterations_completed", None)
        wr = getattr(run, "best_win_rate", None)
        print(f"[{int(time.time()-t0)}s] autoscientist {run_id}: status={status} iters={iters} best_win_rate={wr}", flush=True)
        if status in ("succeeded", "completed", "failed", "cancelled", "error"):
            state["autoscientist_final"] = d
            STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            print("AUTOSCIENTIST FINISHED:", json.dumps(d, indent=2, default=str), flush=True)
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
