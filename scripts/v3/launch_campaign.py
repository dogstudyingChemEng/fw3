#!/usr/bin/env python3
"""Detached order/policy jobs on explicitly allowed physical GPUs 0, 1, and 2."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
JOBS = {
    0: ("orderA_storage", "conll2003,scierc,wnut17,fewnerd", "storage_first", .48),
    1: ("orderB_storage", "fewnerd,wnut17,scierc,conll2003", "storage_first", .43),
    2: ("orderA_accuracy", "conll2003,scierc,wnut17,fewnerd", "accuracy_first", .85),
    3: ("orderB_accuracy", "fewnerd,wnut17,scierc,conll2003", "accuracy_first", .52),
}

ALLOWED_GPUS = {0, 1, 2}
JOBS_BY_NAME = {row[0]: row for row in JOBS.values()}


def selected_jobs(gpus: str, jobs: str | None) -> list[tuple[int, str]]:
    physical = [int(value) for value in gpus.split(",")]
    if not physical or len(set(physical)) != len(physical) or not set(physical) <= ALLOWED_GPUS:
        raise ValueError("physical GPUs must be unique members of 0,1,2; GPU3 is disabled")
    names = jobs.split(",") if jobs else [JOBS[gpu][0] for gpu in physical]
    if len(names) != len(physical) or len(set(names)) != len(names) or not set(names) <= JOBS_BY_NAME.keys():
        raise ValueError("--jobs must name one distinct known job per physical GPU")
    return list(zip(physical, names))


def process_start_ticks(pid: int) -> int | None:
    try:
        return int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19])
    except (FileNotFoundError, ProcessLookupError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2")
    parser.add_argument("--jobs", help="comma-separated job names, paired with physical --gpus")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--signature-text-batch-size", type=int, default=16)
    parser.add_argument("--signature-direction-batch-size", type=int, default=8)
    parser.add_argument("--memory-fractions", default="", metavar="GPU=FRACTION,...",
                        help="explicit per-process limits matched to currently available GPU memory")
    parser.add_argument("--signature-backend", choices=["jvp", "legacy_response"], default="jvp")
    parser.add_argument("--signature-validation", type=Path)
    parser.add_argument("--reuse-independent-from", type=Path, action="append", default=[],
                        help="read verified Independent prediction caches from the matching job in a preserved campaign")
    parser.add_argument("--reuse-independent-cache-source", type=Path, action="append", default=[],
                        help="additional preserved run whose exact-identity Independent evaluations may be reused by all jobs")
    parser.add_argument("--reuse-dense-cache-source", type=Path, action="append", default=[],
                        help="matching JVP run with completed dense-update predictions to verify before startup")
    parser.add_argument("--reuse-routing-from", type=Path,
                        help="reuse provenance-matched training-text prototypes from the matching preserved job")
    args = parser.parse_args()
    try:
        selected = selected_jobs(args.gpus, args.jobs)
    except ValueError as error:
        parser.error(str(error))
    fractions = {}
    for item in filter(None, args.memory_fractions.split(",")):
        try:
            gpu_text, fraction_text = item.split("=", 1)
            gpu_index, fraction_value = int(gpu_text), float(fraction_text)
        except ValueError:
            parser.error("memory fractions must be GPU=FRACTION pairs")
        if gpu_index not in ALLOWED_GPUS or not 0 < fraction_value <= 1:
            parser.error("memory fraction GPU must be 0–2 and value must be in (0, 1]")
        fractions[gpu_index] = fraction_value
    if args.signature_backend == "jvp" and args.signature_validation is None:
        parser.error("the JVP campaign requires --signature-validation from a successful real-model validation")
    campaign = args.root.resolve()
    campaign.mkdir(parents=True, exist_ok=True)
    (campaign / "launch_records").mkdir(exist_ok=True)
    for gpu, name in selected:
        _, order, policy, fraction = JOBS_BY_NAME[name]
        fraction = fractions.get(gpu, fraction)
        output = campaign / name
        log = campaign / f"{name}.log"
        record_path = campaign / "launch_records" / (f"{name}.json" if args.jobs else f"gpu{gpu}.json")
        if output.exists() or log.exists() or record_path.exists():
            raise FileExistsError(f"refusing to relaunch existing job: {name}")
        cmd = [sys.executable, str(ROOT / "scripts/v3/run_select.py"), "--artifact-dir", str(output),
               "--order", order, "--seed", "13", "--policy", policy, "--device", "cuda",
               "--batch-size", str(args.batch_size), "--cpu-threads", "8", "--memory-fraction", str(fraction),
               "--signature-cache", str(campaign / "signature_cache"),
               "--signature-probe-bytes", "1200000000", "--signature-backend", args.signature_backend,
               "--signature-text-batch-size", str(args.signature_text_batch_size),
               "--signature-direction-batch-size", str(args.signature_direction_batch_size)]
        if args.signature_validation is not None:
            cmd.extend(["--signature-validation", str(args.signature_validation.resolve())])
        for source in args.reuse_independent_from:
            matching = source.resolve() / name
            if not matching.is_dir():
                raise FileNotFoundError(f"no corresponding independent cache source: {matching}")
            cmd.extend(["--reuse-independent-cache", str(matching)])
        for source in args.reuse_independent_cache_source:
            if not source.is_dir():
                raise FileNotFoundError(source)
            cmd.extend(["--reuse-independent-cache", str(source.resolve())])
        for source in args.reuse_dense_cache_source:
            if not source.is_dir():
                raise FileNotFoundError(source)
            cmd.extend(["--reuse-dense-cache", str(source.resolve())])
        if args.reuse_routing_from is not None:
            prototypes = args.reuse_routing_from.resolve() / name / "routing_assets" / "prototype_cache"
            if not prototypes.is_dir():
                raise FileNotFoundError(prototypes)
            cmd.extend(["--prototype-source", str(prototypes)])
        for scene in order.split(","):
            adapter = ROOT / "artifacts/scfc_select_v2/runs/phase2/independent" / scene / "seed13/best_adapter"
            cmd.extend(["--temp-adapter", f"{scene}={adapter}"])
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1",
               "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8",
               "TOKENIZERS_PARALLELISM": "false"}
        with log.open("x") as handle:
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        record = {"gpu": gpu, "name": name, "pid": process.pid, "policy": policy, "order": order.split(","),
                  "batch_size": args.batch_size, "memory_fraction": fraction, "command": cmd,
                  "signature_backend": args.signature_backend,
                  "start_ticks": process_start_ticks(process.pid),
                  "created_utc": datetime.now(timezone.utc).isoformat(), "log": str(log), "output": str(output)}
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps({key: record[key] for key in ("gpu", "name", "pid", "output")}), flush=True)


if __name__ == "__main__":
    main()
