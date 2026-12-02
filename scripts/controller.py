#!/usr/bin/env python3
"""Lightweight dependency/memory-aware launcher for remaining SCFC runs.

Runs forever, checking every 5 minutes.  It never kills or overwrites anything;
it only launches a missing canonical run when prerequisites are present, no
running process exists, and a GPU has enough free memory.  Every launch is
recorded under logs/controller_launched/.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ART = ROOT / "artifacts/final_scfc_lora_experiments"
LOGS = ROOT / "logs"
MARK = LOGS / "controller_launched"
MARK.mkdir(parents=True, exist_ok=True)
CONTROL_LOG = LOGS / "controller.log"


def log(msg: str) -> None:
    with CONTROL_LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} | {msg}\n")


def gpu_free() -> list[tuple[int, int]]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout
    values = []
    for line in out.splitlines():
        try:
            idx, free = [item.strip() for item in line.split(",")[:2]]
            if int(idx) == 3:
                continue
            values.append((int(idx), int(free)))
        except ValueError:
            continue
    return sorted(values, key=lambda item: -item[1])


def launched(name: str) -> bool:
    return (MARK / f"{name}.json").exists()


def running(run_id: str) -> bool:
    result = subprocess.run(["pgrep", "-f", f"--run-id {run_id}"], capture_output=True, text=True)
    return bool(result.stdout.strip())


def has_eval(path: Path) -> bool:
    return path.exists()


def json_status(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("status")
    except Exception:
        return None


def launch(name: str, run_id: str, cmd: list[str], *, min_free_mb: int) -> bool:
    if launched(name) or running(run_id):
        return False
    for gpu, free in gpu_free():
        if free >= min_free_mb:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["PYTHONPATH"] = "."
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            env["TOKENIZERS_PARALLELISM"] = "false"
            log_path = LOGS / f"{name}.log"
            with log_path.open("a", encoding="utf-8") as handle:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            (MARK / f"{name}.json").write_text(json.dumps({"run_id": run_id, "pid": proc.pid, "gpu": gpu, "cmd": cmd}, indent=2))
            log(f"launched {name} run_id={run_id} gpu={gpu} pid={proc.pid}")
            return True
    return False


def resume_paused_once() -> None:
    marker = MARK / "resumed_paused.json"
    if marker.exists():
        return
    paused_file = LOGS / "paused_jobs.json"
    if not paused_file.exists():
        return
    try:
        payload = json.loads(paused_file.read_text())
    except Exception:
        return
    resumed = []
    for item in payload.get("pids", []):
        pid = item[0] if isinstance(item, (list, tuple)) else item
        try:
            os.kill(int(pid), signal.SIGCONT)
            resumed.append(pid)
        except ProcessLookupError:
            pass
    marker.write_text(json.dumps({"resumed": resumed}, indent=2))
    log(f"resumed paused pids {resumed}")


def stage7_run(method: str, order: str, seed: int, suffix: str = "") -> tuple[str, str, list[str]]:
    run_id = f"stage7_{method}_order{order}_seed{seed}{suffix}"
    out = ART / "stage7_scene_flow" / method / f"order{order}" / f"seed{seed}"
    cmd = [
        "python", "scripts/run_stage7.py", "--method", method, "--order", order, "--seed", str(seed),
        "--artifact-dir", str(out.relative_to(ROOT)), "--run-id", run_id,
    ]
    return run_id, str(out.relative_to(ROOT)), cmd


def stage8_run(method: str, seed: int) -> tuple[str, str, list[str]]:
    run_id = f"stage8_{method}_orderA_seed{seed}"
    out = ART / "stage8_multiseed" / method / f"seed{seed}"
    cmd = [
        "python", "scripts/run_stage7.py", "--method", method, "--order", "A", "--seed", str(seed),
        "--artifact-dir", str(out.relative_to(ROOT)), "--run-id", run_id,
    ]
    return run_id, str(out.relative_to(ROOT)), cmd


def main() -> None:
    log("controller started")
    while True:
        try:
            # 1. Stage-3/7 training retries that were never relaunched canonically.
            retries = [
                ("stage3_d002_static_restart", "stage3_d002_static_seed13_restart",
                 ["python", "scripts/run_stage3.py", "--method", "d002_static", "--seed", "13",
                  "--artifact-dir", "artifacts/final_scfc_lora_experiments/stage3_static/seed13/d002_static",
                  "--run-id", "stage3_d002_static_seed13_restart"]),
                ("stage3_d003_static_restart", "stage3_d003_static_seed13_restart",
                 ["python", "scripts/run_stage3.py", "--method", "d003_static", "--seed", "13",
                  "--artifact-dir", "artifacts/final_scfc_lora_experiments/stage3_static/seed13/d003_static",
                  "--run-id", "stage3_d003_static_seed13_restart"]),
                ("stage7_sequential_stream_orderA_restart3", "stage7_sequential_stream_orderA_seed13_restart3",
                 ["python", "scripts/run_stage7.py", "--method", "sequential_stream", "--order", "A", "--seed", "13",
                  "--artifact-dir", "artifacts/final_scfc_lora_experiments/stage7_scene_flow/sequential_stream/orderA/seed13",
                  "--run-id", "stage7_sequential_stream_orderA_seed13_restart3"]),
                ("stage7_d002_stream_orderA_retry2", "stage7_d002_stream_orderA_seed13_restart2",
                 ["python", "scripts/run_stage7.py", "--method", "d002_stream", "--order", "A", "--seed", "13",
                  "--artifact-dir", "artifacts/final_scfc_lora_experiments/stage7_scene_flow/d002_stream/orderA/seed13",
                  "--run-id", "stage7_d002_stream_orderA_seed13_restart2"]),
                ("stage7_d003_stream_orderA_retry2", "stage7_d003_stream_orderA_seed13_restart2",
                 ["python", "scripts/run_stage7.py", "--method", "d003_stream", "--order", "A", "--seed", "13",
                  "--artifact-dir", "artifacts/final_scfc_lora_experiments/stage7_scene_flow/d003_stream/orderA/seed13",
                  "--run-id", "stage7_d003_stream_orderA_seed13_restart2"]),
                ("stage7_sequential_stream_orderB_retry", "stage7_sequential_stream_orderB_seed13_restart2",
                 ["python", "scripts/run_stage7.py", "--method", "sequential_stream", "--order", "B", "--seed", "13",
                  "--artifact-dir", "artifacts/final_scfc_lora_experiments/stage7_scene_flow/sequential_stream/orderB/seed13",
                  "--run-id", "stage7_sequential_stream_orderB_seed13_restart2"]),
                ("stage7_d002_stream_orderB", "stage7_d002_stream_orderB_seed13",
                 ["python", "scripts/run_stage7.py", "--method", "d002_stream", "--order", "B", "--seed", "13",
                  "--artifact-dir", "artifacts/final_scfc_lora_experiments/stage7_scene_flow/d002_stream/orderB/seed13",
                  "--run-id", "stage7_d002_stream_orderB_seed13"]),
                ("stage7_d003_stream_orderB", "stage7_d003_stream_orderB_seed13",
                 ["python", "scripts/run_stage7.py", "--method", "d003_stream", "--order", "B", "--seed", "13",
                  "--artifact-dir", "artifacts/final_scfc_lora_experiments/stage7_scene_flow/d003_stream/orderB/seed13",
                  "--run-id", "stage7_d003_stream_orderB_seed13"]),
            ]
            for name, run_id, cmd in retries:
                out = Path(cmd[cmd.index("--artifact-dir") + 1])
                if (ROOT / out / "evaluation.json").exists():
                    continue
                threshold = 24000 if "stage3_d002" in name else 17000
                if launch(name, run_id, cmd, min_free_mb=threshold):
                    time.sleep(30)
                    break

            stage5_status = json_status(ART / "stage5_residual_ablation/seed13/residual_ablation.json")
            if stage5_status == "complete":
                resume_paused_once()
                # Stage-7 SCFC Order A reuses Stage-5 states.
                for method in ("scfc_coefficient_only", "scfc_fixed_rank", "scfc_adaptive"):
                    run_id, rel, cmd = stage7_run(method, "A", 13)
                    if (ROOT / rel / "evaluation.json").exists():
                        continue
                    if launch(f"stage7_{method}_orderA", run_id, cmd, min_free_mb=5000):
                        time.sleep(30)
                        break
                # Stage 6, 9, 10.
                if not (ART / "stage6_dictionary_consolidation/seed13/dictionary_consolidation.json").exists():
                    launch("stage6", "stage6_consolidation_seed13",
                           ["python", "scripts/run_stage6.py"], min_free_mb=5000)
                if not (ART / "stage9_routing_ablation/seed13/routing_ablation.json").exists():
                    launch("stage9", "stage9_routing_ablation_seed13",
                           ["python", "scripts/run_stage9.py"], min_free_mb=5000)
                if not (ART / "stage10_history_sensitivity/seed13/history_sensitivity.json").exists():
                    launch("stage10", "stage10_history_sensitivity_seed13",
                           ["python", "scripts/run_stage10.py"], min_free_mb=5000)

            # 3. Stage 8 individual runs once adapters and Stage-7 seed-13 methods exist.
            stage2_ok = all(
                (ART / f"stage2_independent/seed{s}/fewnerd/evaluation.json").exists() for s in (42, 123)
            )
            stage7_ok = all(
                (ART / f"stage7_scene_flow/{m}/orderA/seed13/evaluation.json").exists()
                for m in ("kmerge_stream", "share_stream", "scfc_adaptive")
            )
            if stage2_ok and stage7_ok:
                for method in ("kmerge_stream", "share_stream", "scfc_adaptive"):
                    for seed in (42, 123):
                        run_id, rel, cmd = stage8_run(method, seed)
                        if (ROOT / rel / "evaluation.json").exists():
                            continue
                        if launch(f"stage8_{method}_seed{seed}", run_id, cmd, min_free_mb=5000):
                            time.sleep(30)
                            break
                all8 = all(
                    (ART / f"stage8_multiseed/{m}/seed{s}/evaluation.json").exists()
                    for m in ("kmerge_stream", "share_stream", "scfc_adaptive") for s in (42, 123)
                )
                if all8 and json_status(ART / "multiseed_table.json") != "complete":
                    launch("stage8_table", "stage8_table", ["python", "scripts/run_stage8.py"], min_free_mb=1000)

            # 4. Final table when everything is present.
            compatibility_path = ART / "stage4_compatibility/seed13/compatibility_signal_comparison.json"
            compatibility_ok = False
            if compatibility_path.exists():
                try:
                    compatibility_ok = len(json.loads(compatibility_path.read_text()).get("pairs") or []) == 6
                except Exception:
                    compatibility_ok = False
            required_ok = (
                compatibility_ok
                and json_status(ART / "stage5_residual_ablation/seed13/residual_ablation.json") == "complete"
                and json_status(ART / "stage6_dictionary_consolidation/seed13/dictionary_consolidation.json") == "complete"
                and json_status(ART / "stage9_routing_ablation/seed13/routing_ablation.json") == "complete"
                and json_status(ART / "stage10_history_sensitivity/seed13/history_sensitivity.json") == "complete"
                and json_status(ART / "multiseed_table.json") == "complete"
            )
            stage3_ok = all(json_status(ART / f"stage3_static/seed13/{m}/evaluation.json") == "complete" for m in ("sequential_static", "d002_static", "d003_static", "kmerge_static", "share_static"))
            stage7_all = all(
                json_status(ART / f"stage7_scene_flow/{m}/order{o}/seed13/evaluation.json") == "complete"
                for m in ("independent", "sequential_stream", "d002_stream", "d003_stream", "kmerge_stream", "share_stream", "scfc_coefficient_only", "scfc_fixed_rank", "scfc_adaptive")
                for o in ("A", "B")
            )
            if stage3_ok and stage7_all and required_ok and json_status(ART / "final_summary.json") != "complete":
                launch("stage11", "stage11", ["python", "scripts/run_stage11.py"], min_free_mb=1000)
        except Exception as exc:  # noqa: BLE001
            log(f"controller error: {type(exc).__name__}: {exc}")
        time.sleep(300)


if __name__ == "__main__":
    main()
