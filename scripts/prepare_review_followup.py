"""Prepare or freeze the two explicitly requested follow-up experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scfc_lora.review_followup.common import now, read, write_once  # noqa: E402
from scfc_lora.supplement.runtime import file_hash, require_frozen  # noqa: E402


def prepare(campaign):
    old = ROOT / "artifacts/supplement_20261201_v1"
    review = ROOT / "artifacts/review_supplement_20261202_v1"
    require_frozen(old)
    require_frozen(review)
    cfg = read(review / "protocol.json")
    frozen_selection = read(review / "dare/test_freeze.json")
    candidates = {}
    for seed in cfg["crossner_seeds"]:
        selected = frozen_selection["seeds"][str(seed)]
        specs = {(float(selected[str(rank)]["config"]["drop_rate"]),
                  float(selected[str(rank)]["config"]["lambda_value"])) for rank in (16, 18)}
        if any(lam != 1.0 for _, lam in specs):
            raise ValueError("Expected original lambda=1 dev selections")
        candidates[str(seed)] = [{"name": "ta_l1_dense", "drop_rate": 0.0, "lambda_value": 1.0}]
        candidates[str(seed)] += [
            {"name": f"dare_p{format(p, '.12g').replace('.', 'p')}_l1_dense",
             "drop_rate": p, "lambda_value": lam} for p, lam in sorted(specs)]
    manifest = read(old / "m0_data/crossner_manifest.json")
    scenes = manifest["scenes"]
    counts = {split: sum(len(v[split]) for v in scenes.values()) for split in ("train", "val", "test")}
    if counts != {"train": 700, "val": 2121, "test": 2506}:
        raise ValueError(f"Unexpected CrossNER population: {counts}")
    config = {**cfg, "experiment_id": "followup_20261203_v1", "status": "followup_registered",
              "plan_version": "20261203_followup_v1", "review_campaign": str(review),
              "alpha_control_ranks": [2, 4], "alpha_control_scale": 2.0,
              "dense_candidates": candidates,
              "p0_check_ranks": [8, 16, 18], "p0_check_lambdas": [0.5, 1.0, 2.0],
              "p0_tolerances": {"dense_relative": 1e-6, "fp32_truncated_relative": 1e-4,
                                "bf16_deployment_relative": 1e-2},
              "expected_training_models": 30, "expected_training_steps": 6000,
              "expected_dense_dev_candidates": sum(map(len, candidates.values())),
              "expected_dense_dev_rows": 14847, "expected_alpha_test_rows": 15036,
              "source_counts": counts,
              "selection_policy": "fixed_alpha_control_final_checkpoint; old_dev_selected_dense_union; no_new_selection",
              "statistical_status": "postreview_diagnostic_and_control; old_test_previously_exposed; not_fresh_confirmatory_holdout",
              "dense_precision": "BF16 frozen base plus separately added FP32 dense delta; no SVD truncation or factor quantization",
              "dense_interpretation": "Removal of low-rank deployment constraint; rounding and multiplication order also differ",
              "epsilon": 0.05, "worker_margin_mib": 1024,
              "resource_caps_mib": {"dense-build": 4096, "dense-dev": 16384,
                                    "alpha-train": 12288, "alpha-test": 12032},
              "created_at_utc": now()}
    # Keep only the configuration for this supplement; the old DARE grid is provenance.
    for key in ("expected_new_training_models", "expected_new_training_steps", "expected_new_dev_rows",
                "expected_new_test_rows", "rank_sweep", "stage_peak_mib"):
        config.pop(key, None)
    paths = [old / "protocol.json", old / "m0_frozen.json", review / "protocol.json",
             review / "m0_frozen.json", old / "m0_data/crossner_manifest.json",
             review / "dare/test_freeze.json", review / "environment_spec.json"]
    for seed in cfg["crossner_seeds"]:
        for scene in sorted(scenes):
            paths += [old / "crossner" / f"seed_{seed}" / scene / "i8" / filename
                      for filename in ("train_fp32.pt", "deploy.pt", "train_config.json")]
    inputs = {str(p): file_hash(p) for p in paths}
    draft = campaign / "protocol_draft.json"
    if draft.exists():
        config["created_at_utc"] = read(draft)["created_at_utc"]
    write_once(draft, config)
    write_once(campaign / "inputs.json", inputs)
    write_once(campaign / "environment_spec.json", read(review / "environment_spec.json"))
    return config


def freeze(campaign):
    cfg = read(campaign / "protocol_draft.json")
    validation = read(campaign / "preflight/tests.json")
    environment = read(campaign / "preflight/environment_doc_validation.json")
    smoke = read(campaign / "preflight/gpu_complete.json")
    if validation.get("status") != "passed" or smoke.get("status") != "complete":
        raise ValueError("Tests and GPU engineering smoke must pass before freeze")
    # Environment report is independently authored; check its actual command result.
    if environment.get("execution", {}).get("exit_code") != 0 or environment.get("status") != "passed":
        raise ValueError("Documented environment witness did not pass")
    inputs = read(campaign / "inputs.json")
    for filename, digest in inputs.items():
        if file_hash(Path(filename)) != digest:
            raise ValueError(f"Input changed before freeze: {filename}")
    required = list((ROOT / "scfc_lora/review_followup").glob("*.py"))
    required += list((ROOT / "scfc_lora/supplement").glob("*.py"))
    required += list((ROOT / "scfc_lora/review_supplement").glob("*.py"))
    required += [ROOT / "scfc_lora" / name for name in (
        "lora_composition.py", "span_metrics.py", "span_prompt.py", "span_data.py", "generative_span.py")]
    required += [ROOT / "scripts/dispatch_review_followup.py", Path(__file__),
                 campaign / "EXPERIMENT_PLAN.md", campaign / "inputs.json",
                 campaign / "environment_spec.json", campaign / "preflight/tests.json",
                 campaign / "preflight/environment_doc_validation.json", campaign / "preflight/gpu_complete.json"]
    for name in validation["file_sha256"]:
        if file_hash(Path(name)) != validation["file_sha256"][name]:
            raise ValueError(f"Tested code changed: {name}")
    write_once(campaign / "protocol.json", cfg)
    write_once(campaign / "m0_frozen.json", {
        "ready_for_formal_runs": True, "frozen_at_utc": now(),
        "protocol_sha256": file_hash(campaign / "protocol.json"),
        "frozen_files": {**inputs, **{str(p.resolve()): file_hash(p) for p in required}},
        "scope": "Two post-review diagnostics only; old formal choices/results unchanged",
        "formal_test_started": False})
    require_frozen(campaign)
    return {"status": "frozen", "protocol_sha256": file_hash(campaign / "protocol.json")}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--stage", choices=["prepare", "freeze"], required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if campaign == ROOT or campaign.parent != ROOT / "artifacts":
        raise ValueError("Use a dedicated directory directly under artifacts")
    result = (prepare if args.stage == "prepare" else freeze)(campaign)
    print(json.dumps({"status": result.get("status"), "campaign": str(campaign)}))


if __name__ == "__main__":
    main()
