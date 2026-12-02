"""R203G: allocator-only Few-NERD launcher for the unchanged frozen worker."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
CAP_MIB = 12032
ALLOCATOR = "expandable_segments:True"
RESOURCE_OVERRIDE = {
    "crossner_eval_cap_mib": 12032, "crossner_eval_peak_mib": 12032,
    "fewnerd_eval_cap_mib": 12032, "fewnerd_eval_peak_mib": 12032,
    "fewnerd_allocator": ALLOCATOR, "fewnerd_eval_gpu_order": [1, 2, 3, 0],
    "crossner_train_peak_mib": 12032, "fewnerd_train_peak_mib": 12544,
    "worker_margin_mib": 1024, "reserve_gpu3_for_eval": True,
    "prioritize_live_waiters": True,
}
EXTERNAL_JOBS = {
    "R203D2": {f"fewnerd_i2_s{seed}_train" for seed in (42, 123, 2026)},
    "R203F": {"fewnerd_i4_s13_train", "fewnerd_i4_s123_train",
              "fewnerd_i4_s3407_test", "gap_fewnerd_s13"},
}


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_registration(campaign):
    """Validate the resource-only amendment without importing torch or CUDA."""
    amendment = read_json(campaign / "execution_amendments/R203G.json")
    required = {str(ROOT / f"scripts/{name}.py") for name in
                ("run_review_expandable_worker", "dispatch_review_expandable")}
    if (amendment.get("id") != "R203G" or amendment["resource_override"] != RESOURCE_OVERRIDE
            or not required.issubset(amendment["new_file_sha256"])):
        raise ValueError("Unapproved R203G resource policy or script inventory")
    for filename, expected in amendment["new_file_sha256"].items():
        if sha256(filename) != expected:
            raise ValueError(f"R203G code changed: {filename}")
    for field, relative in (
        ("original_protocol_sha256", "protocol.json"),
        ("original_m0_sha256", "m0_frozen.json"),
        ("parent_amendment_sha256", "execution_amendments/R203E.json"),
        ("engineering_witness_sha256", "engineering_expandable/summary.json"),
        ("engineering_preflight_sha256", "execution_amendments/R203G_preflight.json"),
    ):
        if amendment[field] != sha256(campaign / relative):
            raise ValueError(f"R203G evidence identity differs: {relative}")
    evidence = read_json(campaign / "engineering_expandable/summary.json")
    preflight = read_json(campaign / "execution_amendments/R203G_preflight.json")
    fields = {"example_id", "text", "gold_entities", "generated_token_ids",
              "raw_generation", "parsed_prediction"}
    if (evidence.get("status") != "complete" or evidence.get("passed") is not True
            or evidence.get("samples") != 500 or evidence.get("cap_bytes") != CAP_MIB * 2**20
            or evidence.get("allocator_environment") != ALLOCATOR
            or evidence.get("expandable_segment_observed") is not True
            or evidence.get("dual_raw_metrics_equal") is not True
            or set(evidence.get("differences", {})) != fields
            or any(value != 0 for value in evidence["differences"].values())):
        raise ValueError("R203G equivalence/allocator witness did not pass")
    if (preflight.get("id") != "R203G_preflight"
            or preflight["original_protocol_sha256"] != amendment["original_protocol_sha256"]
            or preflight["script_sha256"] != evidence["script_sha256"]
            or sha256(preflight["script"]) != evidence["script_sha256"]
            or preflight["environment"] != {"PYTORCH_CUDA_ALLOC_CONF": ALLOCATOR}
            or preflight["fixed_inference"] != {"batch": 256, "max_length": 384, "max_new_tokens": 160}):
        raise ValueError("R203G engineering preflight identity differs")
    for filename, expected in evidence["input_sha256"].items():
        if sha256(filename) != expected:
            raise ValueError(f"Engineering witness input changed: {filename}")
    if set(amendment["external_amendment_sha256"]) != set(EXTERNAL_JOBS):
        raise ValueError("R203G external ownership inventory differs")
    for owner, expected in amendment["external_amendment_sha256"].items():
        path = campaign / f"execution_amendments/{owner}.json"
        external = read_json(path)
        if (sha256(path) != expected or external["id"] != owner
                or set(external["approved_jobs"]) != EXTERNAL_JOBS[owner]
                or external["original_protocol_sha256"] != amendment["original_protocol_sha256"]
                or external["original_m0_sha256"] != amendment["original_m0_sha256"]):
            raise ValueError(f"External retry registration changed: {owner}")
        for filename, digest in external["new_file_sha256"].items():
            if sha256(filename) != digest:
                raise ValueError(f"External retry code changed: {filename}")
    return amendment


def install_allocator_environment():
    """Fail closed if this entry point is called after torch was imported."""
    if "torch" in sys.modules:
        raise RuntimeError("R203G must configure the allocator before importing torch")
    alternate = os.environ.get("PYTORCH_ALLOC_CONF")
    if alternate is not None and alternate != ALLOCATOR:
        raise ValueError("Conflicting PYTORCH_ALLOC_CONF setting")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ALLOCATOR


def main():
    argv = sys.argv[1:]
    campaign = Path(argv[argv.index("--campaign") + 1]).resolve()
    stage = argv[argv.index("--stage") + 1]
    dataset = argv[argv.index("--dataset") + 1] if "--dataset" in argv else None
    if stage not in {"rank-test", "gap-test"} or dataset != "fewnerd":
        raise ValueError("R203G launcher is registered only for Few-NERD inference")
    amendment = verify_registration(campaign)
    install_allocator_environment()
    sys.path.insert(0, str(ROOT))
    import torch
    from scfc_lora.review_supplement import worker
    from scfc_lora.review_supplement.common import now
    from scfc_lora.supplement.runtime import atomic_json

    torch.cuda.init()
    torch.cuda.set_device(0)
    cap_bytes = CAP_MIB * 2**20
    torch.cuda.set_per_process_memory_fraction(
        cap_bytes / torch.cuda.get_device_properties(0).total_memory, 0)
    os.environ["SCFC_CUDA_EVAL_PEAK_MIB"] = str(CAP_MIB)
    record = {
        "started_at_utc": now(), "pid": os.getpid(), "argv": sys.argv,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "allocator_cap_bytes": cap_bytes, "allocator_environment": ALLOCATOR,
        "stage": stage, "dataset": dataset,
        "amendment_sha256": sha256(campaign / "execution_amendments/R203G.json"),
        "witness_sha256": amendment["engineering_witness_sha256"],
        "protocol_sha256": amendment["original_protocol_sha256"],
        "m0_sha256": amendment["original_m0_sha256"],
        "launcher_sha256": sha256(Path(__file__)),
        "scope": "Allocator only; frozen weights, precision, batch256 and decoding unchanged",
    }
    destination = campaign / "resource_runs" / f"pid_{os.getpid()}_R203G.json"
    if destination.exists():
        raise FileExistsError("R203G resource run record already exists")
    atomic_json(destination, record)
    print(f"R203G allocator {ALLOCATOR}, cap bytes: {cap_bytes}", flush=True)
    worker.main()


if __name__ == "__main__":
    main()
