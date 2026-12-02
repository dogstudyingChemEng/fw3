"""R203D2 validation-only correction for the already authorized I2 recovery.

The immutable R203D script supplies admission, locking, archival and attempt2
execution. This version replaces only its artifact validators: frozen I2 workers
save BF16 deploy.pt, not train_fp32.pt. Existing R203D journals keep their original
authorization hash; D2 provenance is recorded separately in the dynamic state.
No model, optimizer, batch, seed, training-step or numerical code is replaced.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
from scfc_lora.review_supplement.common import read  # noqa: E402
from scfc_lora.supplement.packages import load_package, payload_bytes  # noqa: E402
from scfc_lora.supplement.runtime import file_hash, stable_seed  # noqa: E402
from scripts import retry_review_oom as legacy  # noqa: E402


ORIGINAL_VERIFY = legacy.verify_amendment
ORIGINAL_SAVE_STATE = legacy.save_state
require = legacy.require
VALIDATION_EVIDENCE = {}


def verify_amendment(campaign, cfg):
    parent, evidence = ORIGINAL_VERIFY(campaign, cfg)
    path = campaign / "execution_amendments/R203D2.json"
    amendment = read(path)
    require(amendment.get("id") == "R203D2", "R203D2 validation amendment required")
    require(amendment["new_file_sha256"].get(str(Path(__file__).resolve())) == file_hash(Path(__file__)),
            "R203D2 script hash differs")
    for filename, digest in amendment["new_file_sha256"].items():
        require(file_hash(Path(filename)) == digest, f"R203D2 file changed: {filename}")
    require(amendment["parent_amendment_sha256"] == evidence["amendment_sha256"], "R203D authorization changed")
    for field, filename in (("original_protocol_sha256", "protocol.json"), ("original_m0_sha256", "m0_frozen.json")):
        require(amendment[field] == file_hash(campaign / filename), f"R203D2 original identity differs: {filename}")
    require(amendment["approved_jobs"] == parent["approved_jobs"]
            and amendment["resource_override"] == parent["resource_override"], "D2 may not change D jobs/resources")
    VALIDATION_EVIDENCE.clear()
    VALIDATION_EVIDENCE.update(id="R203D2", amendment_sha256=file_hash(path),
                               script_sha256=file_hash(Path(__file__)),
                               original_recovery_script_sha256=file_hash(Path(legacy.__file__)),
                               parent_amendment_sha256=evidence["amendment_sha256"],
                               scope="I2 actual deployment artifact contract; no additional training attempt")
    return parent, dict(evidence, validation_correction=dict(VALIDATION_EVIDENCE))


def complete_scene(directory, cfg, seed, scene, samples):
    """Validate the real frozen I2 contract, including hashes, logs and tensors."""
    legacy.validate_train_config(directory / "train_config.json", cfg, seed, scene, samples)
    memory, metrics = read(directory / "train_memory.json"), read(directory / "train_metrics.json")
    steps, expected_seed = cfg["fewnerd_steps"], stable_seed("fewnerd", scene, "i2", seed)
    require(memory.get("status") == "completed" and memory.get("completed_steps") == steps
            and metrics.get("steps") == steps and metrics.get("seed") == expected_seed,
            f"Incomplete or wrong training metrics: {directory}")
    rows = [json.loads(line) for line in (directory / "train.jsonl").read_text().splitlines()]
    require(len(rows) == steps and [r["step"] for r in rows] == list(range(1, steps + 1))
            and all(math.isfinite(r["loss"]) for r in rows)
            and rows[0]["loss"] == metrics["loss_start"] and rows[-1]["loss"] == metrics["loss_end"],
            f"Training log does not contain the frozen full step sequence: {directory}")
    deployed = directory / "deploy.pt"
    receipt = read(directory / "deployment.json")
    package = load_package(deployed)
    require(Path(receipt["path"]).resolve() == deployed.resolve() and receipt["kind"] == package["kind"] == "lora"
            and receipt["sha256"] == file_hash(deployed) and receipt["file_bytes"] == deployed.stat().st_size
            and receipt["parameter_payload_bytes"] == payload_bytes(package), f"Deployment receipt differs: {directory}")
    require(all(row["A"].shape[0] == row["B"].shape[1] == 2
                and row["A"].dtype == row["B"].dtype == torch.bfloat16
                and row["scale"] == cfg["alpha"] / 2 for row in package["modules"].values()),
            f"Not the registered BF16 I2 deployment: {directory}")
    # Optional raw weights are evidence, never a requirement or a substitute for deployment.
    raw = directory / "train_fp32.pt"
    if raw.exists():
        original = load_package(raw)
        require(original["kind"] == "lora" and set(original["modules"]) == set(package["modules"])
                and all(r["A"].dtype == r["B"].dtype == torch.float32 and r["A"].shape[0] == r["B"].shape[1] == 2
                        for r in original["modules"].values()), f"Invalid optional FP32 evidence: {directory}")


def inspect_failure(campaign, cfg, name, scenes):
    require(name in legacy.APPROVED, "Job outside R203D approved list")
    seed = legacy.APPROVED[name]
    receipt_path = campaign / "jobs" / f"{name}_attempt1/receipt.json"
    receipt = read(receipt_path)
    require(receipt.get("status") == "failed" and receipt.get("exit_code") not in (None, 0)
            and receipt.get("gpu") == 1 and not any(legacy.live(receipt.get(k)) for k in ("wrapper_pid", "child_pid")),
            "Original GPU1 attempt is not failed/dead")
    argv = receipt.get("argv", [])
    require(bool(argv) and argv == legacy.worker_argv(campaign, seed, argv[0]) and Path(argv[0]).is_file(),
            "Original worker command differs")
    base = campaign / "rank_sweep/fewnerd" / f"seed_{seed}"
    require(not (base / "i2_train_complete.json").exists(), "Original job already has a completion marker")
    failures, preserved = [], {}
    for scene in sorted(scenes):
        directory = base / scene / "i2"
        if not directory.exists():
            continue
        legacy.validate_train_config(directory / "train_config.json", cfg, seed, scene, scenes[scene]["train"])
        memory = read(directory / "train_memory.json")
        if (directory / "deploy.pt").exists():
            complete_scene(directory, cfg, seed, scene, scenes[scene]["train"])
            preserved[str(directory)] = legacy.tree_hashes(directory)
            continue
        require(not (directory / "train_fp32.pt").exists(), f"Raw-only partial save needs inspection: {directory}")
        require(memory.get("status") == "failed" and memory.get("error_type") == "OutOfMemoryError",
                f"Incomplete scene is not the approved OOM: {directory}")
        steps = memory.get("completed_steps")
        require(steps is None or (isinstance(steps, int) and not isinstance(steps, bool) and steps >= 0),
                "Invalid completed training-step count")
        failures.append({"scene": scene, "source": str(directory), "files_sha256": legacy.tree_hashes(directory),
                         "completed_steps_present": "completed_steps" in memory, "completed_steps": steps,
                         "memory_record": memory, "resume_training_steps": False})
    require(bool(failures), "No approved weight-free OOM scene")
    return {"name": name, "seed": seed, "receipt_path": str(receipt_path), "receipt_sha256": file_hash(receipt_path),
            "original_receipt": receipt, "failed_scenes": failures, "preserved_completed_scenes": preserved}


def verify_preserved(journal):
    require(file_hash(Path(journal["receipt_path"])) == journal["receipt_sha256"], "Original failure receipt changed")
    for directory, expected in journal["preserved_completed_scenes"].items():
        actual = legacy.tree_hashes(Path(directory))
        require(all(actual.get(filename) == digest for filename, digest in expected.items()),
                f"Previously complete training file changed: {directory}")
        # E may legitimately produce test files after a training completion marker.
        require(all(filename.startswith("test/") for filename in set(actual) - set(expected)),
                f"Unexpected new non-test files in preserved training scene: {directory}")


def validate_success(campaign, cfg, name, journal, scenes):
    seed = legacy.APPROVED[name]
    base = campaign / "rank_sweep/fewnerd" / f"seed_{seed}"
    completed = read(base / "i2_train_complete.json")
    identity = {"protocol_sha256": file_hash(campaign / "protocol.json"), "dataset": "fewnerd",
                "seed": seed, "plan_version": cfg["plan_version"], "rank": 2}
    require(completed.get("status") == "complete" and completed.get("identity") == identity
            and completed.get("models") == len(scenes) and set(completed["deployment_sha256"]) == set(scenes),
            "Retry completion identity/model inventory differs")
    for scene in scenes:
        directory = base / scene / "i2"
        complete_scene(directory, cfg, seed, scene, scenes[scene]["train"])
        require(file_hash(directory / "deploy.pt") == completed["deployment_sha256"][scene], "Completed deployment hash differs")
    verify_preserved(journal)
    return completed


def save_state(directory, state):
    state["validation_correction"] = dict(VALIDATION_EVIDENCE)
    ORIGINAL_SAVE_STATE(directory, state)


def run(campaign, *, dry_run=False, poll_seconds=5):
    # Versioned Python-only validator overrides; neither legacy files nor the
    # frozen scientific worker are rewritten. Legacy run holds the original D lock.
    legacy.verify_amendment = verify_amendment
    legacy.inspect_failure = inspect_failure
    legacy.verify_preserved = verify_preserved
    legacy.validate_success = validate_success
    legacy.save_state = save_state
    return legacy.run(campaign, dry_run=dry_run, poll_seconds=poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=5)
    args = parser.parse_args()
    result = run(args.campaign, dry_run=args.dry_run, poll_seconds=args.poll_seconds)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
