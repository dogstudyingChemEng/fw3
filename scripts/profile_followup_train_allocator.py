"""Engineering-only allocator witness; never reuse this model as a formal run."""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from scfc_lora.review_followup.common import configuration, read, scene_data, now  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json, build_model, file_hash  # noqa: E402
from scfc_lora.supplement.run import train_candidate  # noqa: E402
from scfc_lora.supplement.packages import load_package  # noqa: E402


def main():
    campaign = ROOT / "artifacts/followup_20261203_v1"
    output = campaign / "preflight/allocator_training_profile"
    if output.exists():
        raise FileExistsError("Engineering probe requires a fresh output directory")
    output.mkdir()
    cfg = {**configuration(campaign), "alpha": 4.0}
    torch.cuda.init()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(12032 * 2**20 / torch.cuda.get_device_properties(0).total_memory, 0)
    model = build_model(cfg["model_path"])
    reference = campaign / "alpha_control/seed_42/ai/i2"
    record = {"scope": "engineering_only", "started_at": now(), "training_steps_planned": 200,
              "candidate": "i2", "seed": 42, "scene": "ai", "cap_mib": 12032,
              "allocator": "expandable_segments:True", "script_sha256": file_hash(Path(__file__)),
              "reference_deploy_sha256": file_hash(reference / "deploy.pt"),
              "protocol_sha256": file_hash(campaign / "protocol.json")}
    atomic_json(output / "registration.json", record)
    try:
        train_candidate(model, output, "ai", "i2", scene_data(cfg, "crossner"), cfg, "crossner", 42)
        observed = output / "ai/i2"
        lhs, rhs = load_package(observed / "deploy.pt"), load_package(reference / "deploy.pt")
        import json
        left_loss = [json.loads(line)["loss"] for line in (observed / "train.jsonl").read_text().splitlines()]
        right_loss = [json.loads(line)["loss"] for line in (reference / "train.jsonl").read_text().splitlines()]
        factors = all(torch.equal(lhs["modules"][k][name], rhs["modules"][k][name])
                      for k in lhs["modules"] for name in ("A", "B"))
        scales = all(lhs["modules"][k]["scale"] == rhs["modules"][k]["scale"] for k in lhs["modules"])
        losses = left_loss == right_loss and len(left_loss) == 200
        result = {**record, "status": "complete", "exact_model_match": factors and scales,
                  "exact_loss_match": losses, "passed": factors and scales and losses,
                  "train_metrics": read(observed / "train_metrics.json"), "finished_at": now()}
    except Exception as error:
        result = {**record, "status": "failed", "passed": False, "error": repr(error), "finished_at": now()}
        atomic_json(output / "summary.json", result)
        raise
    atomic_json(output / "summary.json", result)
    print("ALLOCATOR_TRAIN_WITNESS", result["passed"], flush=True)


if __name__ == "__main__":
    main()
