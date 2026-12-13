"""Upload the 1,063-row verified Italian SFT dataset and launch Adaption AutoScientist."""

from __future__ import annotations

import json
import os
import pathlib
from datetime import datetime, timezone

import adaption

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "data" / "adaption_run_state.json"


def load_client() -> adaption.Adaption:
    key = os.environ.get("ADAPTION_API_KEY") or pathlib.Path("/root/.config/adaptionlabs/api_key").read_text().strip()
    return adaption.Adaption(api_key=key)


def main() -> None:
    client = load_client()
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))

    if "sft_dataset_id" not in state:
        sft_path = ROOT / "data" / "railrights_it_sft_1063.jsonl"
        print(f"Uploading {sft_path} to Adaption...", flush=True)
        up = client.datasets.upload_file(
            str(sft_path),
            name="railrights_it_sft_1063_verified_v1",
            processing_mode="raw",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        state["sft_dataset_id"] = up.dataset_id
        state["sft_uploaded_at"] = datetime.now(timezone.utc).isoformat()
        STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print("Uploaded sft_dataset_id:", up.dataset_id, flush=True)

    sft_id = state["sft_dataset_id"]
    st = client.datasets.wait_for_completion(sft_id, initial_interval=2.0, max_interval=10.0, timeout=300.0)
    print("SFT dataset status:", st.status, flush=True)

    if "autoscientist_run_id" not in state:
        print("Launching Adaption AutoScientist SFT on Qwen/Qwen3.5-4B...", flush=True)
        run = client.autoscientist.create(
            dataset_id=sft_id,
            model="Qwen/Qwen3.5-4B",
            training_method="instruction",
            data_format="instruction",
            column_mapping={"prompt": "prompt", "completion": "completion"},
            max_iterations=2,
            idempotency_key="railrights-it-sft-1063-qwen35-4b-v1",
        )
        run_dict = run.model_dump() if hasattr(run, "model_dump") else str(run)
        state["autoscientist_run_id"] = getattr(run, "id", None) or getattr(run, "experiment_id", None)
        state["autoscientist_create_response"] = run_dict
        STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print("AUTOSCIENTIST LAUNCHED:", json.dumps(run_dict, indent=2, default=str), flush=True)
    else:
        print("Reusing existing autoscientist_run_id:", state["autoscientist_run_id"], flush=True)


if __name__ == "__main__":
    main()
