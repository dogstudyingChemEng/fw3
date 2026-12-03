"""Run one isolated unit of the frozen follow-up campaign."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import torch

from scfc_lora.supplement.runtime import atomic_json, file_hash, precision_settings
from .common import configuration, now


def engineering_preflight(campaign, cfg):
    from scfc_lora.supplement.packages import install_lora, load_package
    from scfc_lora.supplement.run import train_candidate
    from scfc_lora.supplement.runtime import build_model, clear_slots, evaluate
    from .common import scene_data

    scenes = scene_data(cfg, "crossner")
    subset = {"ai": {**scenes["ai"], "train": scenes["ai"]["train"][:8]}}
    model = build_model(cfg["model_path"])
    directory = campaign / "preflight/alpha_smoke"
    for rank in (2, 4):
        local_cfg = {**cfg, "alpha": float(2 * rank)}
        train_candidate(model, directory, "ai", f"i{rank}", subset, local_cfg,
                        "crossner", 13, steps=2)
        package = load_package(directory / "ai" / f"i{rank}" / "deploy.pt")
        if any(values["scale"] != 2 for values in package["modules"].values()):
            raise AssertionError("Effective scale changed during smoke serialization")
    clear_slots(model)
    path = directory / "ai/i4/deploy.pt"
    install_lora(model, "adapter", load_package(path))
    metrics = evaluate(model, scenes["ai"]["val"], scenes["ai"]["types"],
                       directory / "ai/i4/full_val_engineering", batch_size=cfg["eval_batch"],
                       max_length=cfg["max_length"], max_new_tokens=cfg["max_new_tokens"],
                       identity={"scope": "engineering_only_not_scientific_result",
                                 "package_sha256": file_hash(path)})
    result = {"status": "complete", "scope": "engineering_only", "training_steps": 4,
              "models": 2, "validation_samples": metrics["samples"],
              "metrics": metrics, "precision": precision_settings(), "finished_at": now()}
    atomic_json(campaign / "preflight/gpu_complete.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--stage", required=True,
                        choices=["preflight", "dense-build", "dense-dev", "alpha-train", "alpha-test"])
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--allocator-cap-mib", type=int, default=0)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    cfg = configuration(campaign, preflight=args.stage == "preflight")
    if args.seed not in cfg["crossner_seeds"]:
        raise ValueError("Unregistered seed")
    torch.set_num_threads(4)
    torch.cuda.init()
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.allocator_cap_mib:
        torch.cuda.set_per_process_memory_fraction(
            args.allocator_cap_mib * 2**20 / torch.cuda.get_device_properties(0).total_memory, 0)
    run_id = f"{time.time_ns()}_pid_{os.getpid()}"
    record = {"started_at": now(), "args": vars(args) | {"campaign": str(campaign)},
              "pid": os.getpid(), "precision": precision_settings(),
              "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "allocator_environment": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}
    atomic_json(campaign / "resource_runs" / f"{run_id}.json", record)
    if args.stage == "preflight":
        result = engineering_preflight(campaign, cfg)
    elif args.stage.startswith("alpha-"):
        from .alpha import test_run, train_run
        result = (train_run if args.stage == "alpha-train" else test_run)(
            campaign, cfg, args.seed, args.rank)
    else:
        from .dense import build_run, dev_run
        result = (build_run if args.stage == "dense-build" else dev_run)(campaign, cfg, args.seed)
    atomic_json(campaign / "resource_runs" / f"{run_id}_complete.json",
                {**record, "finished_at": now(), "result_status": result.get("status"),
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
    print("FOLLOWUP_COMPLETE", args.stage, args.seed, args.rank, flush=True)


if __name__ == "__main__":
    main()
