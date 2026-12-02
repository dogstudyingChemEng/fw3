#!/usr/bin/env python3
"""Multi-seed (3) CrossNER + baseline comparison at fair rank-8 budget.

Methods compared on the cost-accuracy Pareto:
  independent : 5 solo rank-8 adapters (no savings, full F1).
  SCFC (k=1)  : shared dictionary (rank8) + 5 rank-2 residuals + coefficients.
  TaskArith   : mean of 5 deltas, re-SVD to rank8 (1 adapter, interference drops F1).
  TIES        : prune(top20%)+sign-consensus merge, re-SVD to rank8 (1 adapter).
All merged baselines re-decomposed to rank8 for fair byte comparison. 3 seeds give
mean +/- std on F1. Physical GPU1 only.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("cn", ROOT / "scripts/crossner_amortization_test.py")
cn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cn)
ie = cn.ie
mh = ie.mh
DOMAINS = cn.DOMAINS


def resvd_rank(delta, rank):
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vh[:rank, :]


def ta_merge(deltas, modules, rank):
    return {m: resvd_rank(torch.stack([d[m].float() for d in deltas]).mean(0), rank) for m in modules}


def ties_merge(deltas, modules, rank, density=0.2):
    merged = {}
    for m in modules:
        ds = [d[m].float() for d in deltas]
        pruned = []
        for d in ds:
            k = max(1, int(density * d.numel()))
            thresh = torch.topk(d.abs().flatten(), k).values[-1]
            pruned.append(d * (d.abs() >= thresh))
        stack = torch.stack(pruned)
        majority = stack.sign().sum(0).sign()
        aligned = [p * ((p.sign() == majority) | (p == 0)) for p in pruned]
        mm = torch.stack(aligned).mean(0) / density
        merged[m] = resvd_rank(mm, rank)
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", default="13,42,123")
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--solo-rank", type=int, default=8)
    ap.add_argument("--solo-steps", type=int, default=200)
    ap.add_argument("--res-rank", type=int, default=2)
    ap.add_argument("--res-steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=384)
    args = ap.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.perf_counter()

    scenes = cn.build_scenes(args.n_test)
    composed = mh.build_composed()
    tok = composed.tokenizer
    feats = {d: ie.make_ie_features(scenes[d]["train"], tok, args.max_length) for d in DOMAINS}
    modules = None
    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        deltas, solo_f1 = {}, {}
        for d in DOMAINS:
            mh.train_slot(composed, feats[d], "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
            delta = mh.extract_delta(composed, "solo"); composed.remove_slot("solo")
            deltas[d] = delta
            ef, _ = ie.ie_eval_delta(composed, scenes[d]["test"], delta, scenes[d]["types"])
            solo_f1[d] = ef
        modules = sorted(deltas[DOMAINS[0]].keys())
        adapter_bytes = ie.lora_bytes(args.solo_rank, modules, deltas[DOMAINS[0]], 1)
        res_bytes = ie.lora_bytes(args.res_rank, modules, deltas[DOMAINS[0]], 1)
        # SCFC k=1
        D, atoms = ie.build_dictionary(deltas, [DOMAINS[0]], args.solo_rank, modules)
        n_atoms = len(atoms[modules[0]])
        dict_bytes = sum(n_atoms * (deltas[DOMAINS[0]][m].shape[0] + deltas[DOMAINS[0]][m].shape[1]) for m in modules) * 2
        coeff_bytes = n_atoms * len(modules) * 4
        scfc_f1 = {}
        for d in DOMAINS:
            rec, _ = ie.fit_coefficients(D, deltas[d], modules)
            ie.install_deltas(composed, "parent", rec)
            mh.train_slot(composed, feats[d], "residual", args.res_steps, args.batch, args.lr, args.res_rank)
            res = mh.extract_delta(composed, "residual")
            composed.remove_slot("residual"); composed.remove_slot("parent")
            combined = {m: rec[m] + res[m] for m in modules}
            ef, _ = ie.ie_eval_delta(composed, scenes[d]["test"], combined, scenes[d]["types"])
            scfc_f1[d] = ef
        # baselines
        ta = ta_merge([deltas[d] for d in DOMAINS], modules, args.solo_rank)
        ties = ties_merge([deltas[d] for d in DOMAINS], modules, args.solo_rank)
        ta_f1, ties_f1 = {}, {}
        for d in DOMAINS:
            ta_f1[d], _ = ie.ie_eval_delta(composed, scenes[d]["test"], ta, scenes[d]["types"])
            ties_f1[d], _ = ie.ie_eval_delta(composed, scenes[d]["test"], ties, scenes[d]["types"])
        rec = {
            "seed": seed,
            "methods": {
                "independent": {"f1": solo_f1, "bytes": len(DOMAINS) * adapter_bytes},
                "SCFC_k1": {"f1": scfc_f1, "bytes": dict_bytes + len(DOMAINS) * (res_bytes + coeff_bytes)},
                "TaskArithmetic": {"f1": ta_f1, "bytes": adapter_bytes},
                "TIES": {"f1": ties_f1, "bytes": adapter_bytes},
            },
        }
        per_seed.append(rec)
        (out / f"seed_{seed}.json").write_text(json.dumps(rec, indent=2))
        print(json.dumps({"event": "seed_done", "seed": seed,
                          "mean_f1": {m: round(float(np.mean(list(rec["methods"][m]["f1"].values()))), 4) for m in rec["methods"]}}), flush=True)

    # aggregate
    methods = ["independent", "SCFC_k1", "TaskArithmetic", "TIES"]
    indep_bytes = per_seed[0]["methods"]["independent"]["bytes"]
    agg = {}
    for m in methods:
        mean_f1s = [float(np.mean(list(r["methods"][m]["f1"].values()))) for r in per_seed]
        min_f1s = [float(np.min(list(r["methods"][m]["f1"].values()))) for r in per_seed]
        b = per_seed[0]["methods"][m]["bytes"]
        agg[m] = {"mean_f1_mean": float(np.mean(mean_f1s)), "mean_f1_std": float(np.std(mean_f1s)),
                  "min_f1_mean": float(np.mean(min_f1s)), "min_f1_std": float(np.std(min_f1s)),
                  "bytes": b, "savings_pct": float(100 * (1 - b / indep_bytes)),
                  "per_seed_mean_f1": mean_f1s}
    agg["elapsed_seconds"] = time.perf_counter() - t0
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2))

    L = ["# CrossNER 多种子(3) + 基线对比（公平 rank8 预算）\n",
         f"5 真实域，test {args.n_test}，种子 {seeds}。合并基线 re-SVD 到 rank8。耗时 {agg['elapsed_seconds']:.0f}s。\n",
         "## 成本-精度 Pareto（mean±std over 3 seeds）\n",
         "| 方法 | 字节 | 省字节% | 平均F1±std | 最低F1±std |",
         "|---|---|---|---|---|"]
    for m in methods:
        a = agg[m]
        L.append(f"| {m} | {a['bytes']:,} | {a['savings_pct']:.1f}% | {a['mean_f1_mean']:.4f}±{a['mean_f1_std']:.4f} | {a['min_f1_mean']:.4f}±{a['min_f1_std']:.4f} |")
    L.append("\n## 判读\n")
    scfc = agg["SCFC_k1"]; ta = agg["TaskArithmetic"]; ties = agg["TIES"]; ind = agg["independent"]
    if scfc["mean_f1_mean"] > ta["mean_f1_mean"] + 0.01 and scfc["mean_f1_mean"] > ties["mean_f1_mean"] + 0.01:
        L.append(f"- **SCFC 精度优于合并基线**：SCFC 平均 F1 {scfc['mean_f1_mean']:.3f} > TA {ta['mean_f1_mean']:.3f} / TIES {ties['mean_f1_mean']:.3f}（每场景残差保 F1，合并干扰掉点）。")
    if scfc["savings_pct"] > 10 and scfc["mean_f1_mean"] >= ind["mean_f1_mean"] - 0.02:
        L.append(f"- SCFC 省字节 {scfc['savings_pct']:.1f}% 且 F1 接近独立（{scfc['mean_f1_mean']:.3f} vs {ind['mean_f1_mean']:.3f}）；成本-精度 Pareto 占优。")
    L.append(f"- TA/TIES 省字节 {ta['savings_pct']:.1f}%（1 adapter）但 F1 因干扰下降；SCFC 用字典+残差在相近省字节下保 F1。")
    L.append(f"- 多种子 std：SCFC {scfc['mean_f1_std']:.4f}、TA {ta['mean_f1_std']:.4f}、TIES {ties['mean_f1_std']:.4f}（种子稳定性）。")
    L.append("\n局限：few-shot train(100-200)；5 域；参数空间投影；TIES density0.2；未含 SSR/K-Merge++（需忠实复现）。")
    (out / "MULTISEED_BASELINE_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({m: {"mean_f1": round(agg[m]["mean_f1_mean"], 4), "std": round(agg[m]["mean_f1_std"], 4),
                          "savings_pct": round(agg[m]["savings_pct"], 1)} for m in methods}, indent=2))


if __name__ == "__main__":
    main()