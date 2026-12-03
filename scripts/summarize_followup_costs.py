"""Separate formal work, engineering probes and preserved failed attempts."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    c = args.campaign.resolve()
    formal_training = list(c.glob("alpha_control/*/*/i*/train_metrics.json"))
    engineering_training = list(c.glob("preflight/**/train_metrics.json"))
    formal_eval = [*c.glob("alpha_control/*/*/i*/test/metrics.json"),
                   *c.glob("dense_diagnostics/*/candidates/*/*/val/metrics.json")]
    engineering_eval = list(c.glob("preflight/**/metrics.json"))
    failed_training = list(c.glob("failures/**/train_memory.json"))
    numerics = list(c.glob("dense_diagnostics/*/p0_numerical_audit.json"))
    receipts = list(c.glob("jobs/*/receipt.json"))
    elapsed = {"formal_success": 0.0, "formal_failed": 0.0, "engineering": 0.0}
    receipt_states = {}
    for p in receipts:
        r = read(p)
        receipt_states[p.parent.name] = r["status"]
        if "started_utc" not in r or "finished_utc" not in r:
            continue
        seconds = (datetime.fromisoformat(r["finished_utc"]) - datetime.fromisoformat(r["started_utc"])).total_seconds()
        key = "engineering" if p.parent.name.startswith("engineering_") else (
            "formal_success" if r["status"] == "completed" else "formal_failed")
        elapsed[key] += seconds
    formal = {"completed_models": len(formal_training),
              "completed_training_steps": sum(read(p)["steps"] for p in formal_training),
              "completed_generation_units": len(formal_eval),
              "completed_generated_rows": sum(read(p)["samples"] for p in formal_eval),
              "dense_svd_calls": sum(read(p)["svd_calls"] for p in numerics),
              "dense_svd_seconds": sum(read(p)["svd_seconds"] for p in numerics),
              "thin_qr_svd_calls_from_bound_construction_code": 2 * sum(read(p)["module_count"] for p in numerics)}
    engineering = {"completed_models": len(engineering_training),
                   "completed_training_steps": sum(read(p)["steps"] for p in engineering_training),
                   "completed_generated_rows": sum(read(p)["samples"] for p in engineering_eval)}
    witness = c / "preflight/allocator_training_profile/summary.json"
    if witness.exists():
        probe = read(witness)
        engineering["allocator_training_witness_passed"] = probe["passed"]
        engineering["allocator_profile_measured_section_seconds"] = (
            datetime.fromisoformat(probe["finished_at"])
            - datetime.fromisoformat(probe["started_at"])).total_seconds()
        engineering["allocator_profile_timing_scope"] = (
            "Training and comparison subsection within the engineering_expandable_train "
            "job receipt. Already included in completed_worker_elapsed_seconds.engineering; "
            "do not add it again. Model loading is outside this subsection but within the job receipt.")
    environment_witness = c / "preflight/environment_doc_validation.json"
    if environment_witness.exists():
        execution = read(environment_witness)["execution"]
        engineering["environment_witness_elapsed_seconds"] = (
            datetime.fromisoformat(execution["finished_at_utc"])
            - datetime.fromisoformat(execution["started_at_utc"])).total_seconds()
        engineering["environment_witness_timing_scope"] = (
            "Separate four-GPU environment check; not in job receipts and not formal training or generation.")
    failed = {"archived_train_memory_records": len(failed_training),
              "completed_optimizer_steps_before_failure": sum(read(p).get("completed_steps", 0) for p in failed_training),
              "failed_job_attempts": sum(v == "failed" for k, v in receipt_states.items()
                                         if not k.startswith("engineering_"))}
    inputs = formal_training + engineering_training + formal_eval + engineering_eval + failed_training + numerics + receipts
    if witness.exists():
        inputs.append(witness)
    if environment_witness.exists():
        inputs.append(environment_witness)
    expected = {"models": 30, "steps": 6000, "rows": 29883, "dense_svd_calls": 96}
    result = {"status": "complete" if (formal["completed_models"] == expected["models"]
               and formal["completed_training_steps"] == expected["steps"]
               and formal["completed_generated_rows"] == expected["rows"]
               and formal["dense_svd_calls"] == expected["dense_svd_calls"]
               and all(v in {"completed", "failed"} for v in receipt_states.values())) else "partial",
              "expected_formal": expected, "formal": formal, "engineering": engineering,
              "preserved_failures": failed, "completed_worker_elapsed_seconds": elapsed,
              "timing_definition": "Sum of completed job-receipt worker wall times on shared GPUs, including concurrent workers; not exclusive GPU-hours or elapsed campaign wall time. Allocator probe is included in engineering receipts; its subsection timer must not be added again. CPU audit/report work is not fully timed.",
              "receipt_states": receipt_states,
              "input_sha256": {str(p.relative_to(c)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    (c / "cost_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: result[key] for key in ("status", "formal", "engineering", "preserved_failures")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
