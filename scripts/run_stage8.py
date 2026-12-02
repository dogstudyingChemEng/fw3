#!/usr/bin/env python3
"""Stage-8 multi-seed confirmation (Order A, seeds 13/42/123).

Independent adapters are reused from Stage 2.  K-Merge, Share and SCFC-adaptive
run Order A for seeds 42 and 123; seed 13 results are read from Stage 7.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registry_util import append_run

ROOT = Path("artifacts/final_scfc_lora_experiments")
STAGE2 = ROOT / "stage2_independent"
STAGE7 = ROOT / "stage7_scene_flow"
STAGE8 = ROOT / "stage8_multiseed"
SCENES = ["conll2003", "scierc", "wnut17", "fewnerd"]


def mean_std(values):
    if len(values) == 1:
        return {"mean": float(values[0]), "std": 0.0, "values": [float(v) for v in values]}
    return {
        "mean": float(statistics.mean(values)),
        "std": float(statistics.stdev(values)),
        "values": [float(v) for v in values],
    }


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage7_run(method: str, seed: int) -> Path | None:
    if seed == 13:
        path = STAGE7 / method / "orderA" / "seed13" / "evaluation.json"
    else:
        path = STAGE8 / method / f"seed{seed}" / "evaluation.json"
    return path if path.exists() else None


def unused_extract_f1(payload: dict) -> dict[str, dict[str, float]]:
    path = Path(payload["_path"])
    data = json.loads(path.read_text(encoding="utf-8"))
    dev = {}
    records = data.get("stage_records") or []
    if records:
        final = records[-1]
        for scene, value in final["dev_f1"].items():
            dev[scene] = float(value)
    else:
        for scene, value in (data.get("final_dev_reference") or {}).items():
            dev[scene] = float(value)
    test = {}
    final_test = data.get("final_test") or {}
    oracle = final_test.get("oracle") or {}
    if "scenes" in oracle:
        for scene, value in oracle["scenes"].items():
            if isinstance(value, dict) and "span_multiset" in value:
                test[scene] = float(value["span_multiset"]["f1"])
            elif isinstance(value, dict) and "f1" in value:
                test[scene] = float(value["f1"])
    return {"dev": dev, "test": test}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,123")
    args = parser.parse_args()
    seeds = [int(item) for item in args.seeds.split(",")]
    STAGE8.mkdir(parents=True, exist_ok=True)
    for method in ("kmerge_stream", "share_stream", "scfc_adaptive"):
        for seed in seeds:
            target = STAGE8 / method / f"seed{seed}"
            if target.exists() and any(target.iterdir()):
                print(f"skip existing {target}")
                continue
            log = STAGE8 / f"{method}_seed{seed}.log"
            command = [
                sys.executable,
                "scripts/run_stage7.py",
                "--method", method,
                "--order", "A",
                "--seed", str(seed),
                "--artifact-dir", str(target),
                "--run-id", f"stage8_{method}_orderA_seed{seed}",
            ]
            print("running", " ".join(command), flush=True)
            with log.open("w", encoding="utf-8") as handle:
                result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                raise RuntimeError(f"stage8 run failed: {method} seed {seed}; see {log}")

    table = {"status": "complete", "order": "A", "seeds": [13] + seeds, "methods": {}}
    # Independent baseline from Stage 2.
    independent = {"per_scene": {}, "macro": {}, "micro": {}}
    for scene in SCENES:
        dev_values, test_values, runs = [], [], []
        for seed in [13] + seeds:
            payload = read_json(STAGE2 / f"seed{seed}" / scene / "evaluation.json")
            dev_values.append(payload["dev"]["span_multiset"]["f1"])
            test_values.append(payload["test"]["span_multiset"]["f1"])
            runs.append({
                "seed": seed,
                "dev": payload["dev"]["span_multiset"],
                "test": payload["test"]["span_multiset"],
            })
        independent["per_scene"][scene] = {"dev": mean_std(dev_values), "test": mean_std(test_values), "runs": runs}
    for split in ("dev", "test"):
        macro_values = []
        micro_values = []
        for index, seed in enumerate([13] + seeds):
            values = [independent["per_scene"][scene][split]["values"][index] for scene in SCENES]
            macro_values.append(sum(values) / len(SCENES))
            tp = fp = fn = 0
            for scene in SCENES:
                metric = independent["per_scene"][scene]["runs"][index][split]
                tp += metric["tp"]; fp += metric["fp"]; fn += metric["fn"]
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            micro_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        independent["macro"][split] = mean_std(macro_values)
        independent["micro"][split] = mean_std(micro_values)
    table["methods"]["independent"] = independent

    for method in ("kmerge_stream", "share_stream", "scfc_adaptive"):
        method_table = {"per_scene": {}, "macro": {}, "micro": {}}
        payloads = {}
        for seed in [13] + seeds:
            path = stage7_run(method, seed)
            if path is None:
                raise FileNotFoundError(f"missing Stage-7/8 result for {method} seed {seed}")
            data = json.loads(path.read_text(encoding="utf-8"))
            payloads[seed] = data
        for scene in SCENES:
            dev_values, test_values = [], []
            for seed in [13] + seeds:
                data = payloads[seed]
                records = data.get("stage_records") or []
                dev = records[-1]["dev_f1"][scene] if records else data.get("final_dev_reference", {}).get(scene)
                test = None
                oracle = (data.get("final_test") or {}).get("oracle") or {}
                if "scenes" in oracle:
                    value = oracle["scenes"][scene]
                    test = value["span_multiset"]["f1"] if "span_multiset" in value else value.get("f1")
                dev_values.append(float(dev))
                test_values.append(float(test))
            method_table["per_scene"][scene] = {"dev": mean_std(dev_values), "test": mean_std(test_values)}
        for split in ("dev", "test"):
            macro_values = []
            micro_values = []
            for index, seed in enumerate([13] + seeds):
                values = [method_table["per_scene"][scene][split]["values"][index] for scene in SCENES]
                macro_values.append(sum(values) / len(SCENES))
                tp = fp = fn = 0
                data = payloads[seed]
                if split == "test":
                    oracle = (data.get("final_test") or {}).get("oracle") or {}
                    for scene in SCENES:
                        metric = (oracle.get("scenes") or {}).get(scene, {})
                        metric = metric.get("span_multiset", metric)
                        tp += int(metric.get("tp", 0)); fp += int(metric.get("fp", 0)); fn += int(metric.get("fn", 0))
                else:
                    tp = fp = fn = 0
                    records = data.get("stage_records") or []
                    spans = (records[-1].get("dev_span") if records else {}) or {}
                    for scene in SCENES:
                        metric = spans.get(scene) or {}
                        tp += int(metric.get("tp", 0)); fp += int(metric.get("fp", 0)); fn += int(metric.get("fn", 0))
                if tp + fp + fn:
                    precision = tp / (tp + fp) if tp + fp else 0.0
                    recall = tp / (tp + fn) if tp + fn else 0.0
                    micro_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
            method_table["macro"][split] = mean_std(macro_values)
            if micro_values:
                method_table["micro"][split] = mean_std(micro_values)
        table["methods"][method] = method_table

    table["notes"] = [
        "Independent adapters are reused from Stage 2; no retraining was performed.",
        "Mean/std use ddof=1 over seeds 13, 42 and 123.",
        "Order B seed 13 is descriptive only; no Order x Seed interaction is estimated.",
    ]
    output = ROOT / "multiseed_table.json"
    output.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "methods": list(table["methods"])}))


if __name__ == "__main__":
    main()
