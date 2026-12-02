#!/usr/bin/env python3
"""Phase-2 remainder pool: keep GPUs 0/1/2 busy, one job per GPU.

Fewnerd seed123 may run on GPU0 with a smaller loss chunk if a memory probe
shows it fits; otherwise it waits for a GPU1/2 slot.  Light jobs fill free slots.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ART = ROOT / "artifacts/scfc_select_v2"
PHASE2 = ART / "runs/phase2/independent"
AUDITS = ART / "audits/phase2"
LOGS = ART / "logs"
LOG = LOGS / "phase2_scheduler2.log"
ALLOWED = [0, 1, 2]


def write(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} | {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def valid(scene: str, seed: int) -> bool:
    rid = f"v2_p2_indep_{scene}_s{seed}"
    ev = PHASE2 / scene / f"seed{seed}" / "evaluation.json"
    au = AUDITS / rid / "audit.json"
    if not ev.exists() or not au.exists():
        return False
    try:
        return (json.loads(ev.read_text()).get("status") == "complete_dev_only_no_test"
                and json.loads(au.read_text()).get("status") == "valid")
    except Exception:
        return False


def gpu_free() -> dict[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    values = {}
    for line in out.splitlines():
        try:
            index, free = [int(x.strip()) for x in line.split(",")[:2]]
        except ValueError:
            continue
        if index in ALLOWED:
            values[index] = free
    return values


def launch(scene: str, seed: int, gpu: int, *, chunk: int | None = None):
    rid = f"v2_p2_indep_{scene}_s{seed}"
    out = PHASE2 / scene / f"seed{seed}"
    if out.exists() and any(out.iterdir()):
        write(f"ERROR non-empty dir {rid}")
        return None
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": ".",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
    })
    if chunk is not None:
        env["V2_LOSS_CHUNK"] = str(chunk)
    handle = (LOGS / f"{rid}.log").open("a", encoding="utf-8")
    proc = subprocess.Popen(
        ["python", "scripts/v2/run_phase2_independent.py", "--scene-id", scene,
         "--seed", str(seed), "--artifact-dir", str(out), "--run-id", rid,
         "--audit-dir", str(AUDITS / rid), "--local-files-only"],
        cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
    )
    write(f"launch {rid} gpu={gpu} pid={proc.pid} chunk={chunk} free={gpu_free().get(gpu)}")
    return proc, handle


def probe_gpu0_chunk(free: int) -> int | None:
    write(f"probing GPU0 chunk sizes with free={free}MB")
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": ".",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    probe = subprocess.run(["python", "scripts/v2/mem_probe.py"], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=900)
    write(f"probe stdout={probe.stdout.strip()[:4000]} stderr={probe.stderr.strip()[-1500:]}")
    try:
        payload = json.loads(probe.stdout.strip().splitlines()[-1])
    except Exception as exc:
        write(f"probe parse error {exc}")
        return None
    for chunk in (128, 96, 64, 32, 16):
        result = payload["results"].get(str(chunk))
        if result and result.get("ok") and result["peak_mb"] + 1500 < free:
            return chunk
    return None


def main() -> None:
    while not valid("conll2003", 13):
        time.sleep(60)
    write("conll2003 seed13 complete; starting remainder pool")
    pending = []
    if not valid("fewnerd", 123):
        pending.append(("fewnerd", 123))
    for scene, seed in (("wnut17", 123), ("conll2003", 42), ("conll2003", 123)):
        if not valid(scene, seed):
            pending.append((scene, seed))
    running: dict[int, tuple[subprocess.Popen, object, str, int]] = {}
    fewnerd_gpu0_chunk: int | None | object = "unprobed"
    failed: list[str] = []
    while pending or running:
        free = gpu_free()
        for gpu in ALLOWED:
            if gpu in running or free.get(gpu, 0) <= 0:
                continue
            for index, (scene, seed) in enumerate(pending):
                is_fewnerd = scene == "fewnerd"
                if is_fewnerd:
                    if gpu == 0:
                        if fewnerd_gpu0_chunk == "unprobed":
                            fewnerd_gpu0_chunk = probe_gpu0_chunk(free[gpu])
                        chunk = fewnerd_gpu0_chunk
                        if chunk is None or free[gpu] < 22000:
                            continue
                    else:
                        if free[gpu] < 30000:
                            continue
                        chunk = None
                else:
                    min_free = 14000 if scene == "conll2003" else 7000
                    if free[gpu] < min_free:
                        continue
                    chunk = None
                launched = launch(scene, seed, gpu, chunk=chunk)
                if launched is None:
                    pending.pop(index)
                    failed.append(f"{scene}_s{seed}")
                    break
                proc, handle = launched
                running[gpu] = (proc, handle, scene, seed)
                pending.pop(index)
                break
        time.sleep(20)
        for gpu in list(running):
            proc, handle, scene, seed = running[gpu]
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            ok = code == 0 and valid(scene, seed)
            write(f"finish {scene} seed{seed} gpu={gpu} code={code} valid={ok}")
            if not ok:
                failed.append(f"{scene}_s{seed}")
            del running[gpu]
    write(f"phase2 remainder pool done failed={failed}")


if __name__ == "__main__":
    main()
