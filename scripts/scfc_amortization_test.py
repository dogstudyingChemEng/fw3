#!/usr/bin/env python3
"""SCFC shared-dictionary amortization test on compatible (math) tasks.

The IE system's core claim is "shared basis + scene coefficients + small residual
saves parameters while maintaining accuracy". On disjoint-schema NER this failed
(more bytes, no F1 gain). Here we test the mechanism on COMPATIBLE tasks where
sharing should work, and compute amortized bytes honestly.

Mechanism (parameter-space projection):
  shared dictionary D = SVD atoms of k source tasks (stored ONCE).
  per task t: coefficients c_t = lstsq(D, delta_t); parent_rec = D @ c_t.
  install parent_rec frozen + train small residual (rank2) on t -> F1 recovery.
Amortized bytes = D (once) + sum_t(c_t) + sum_t(residual_t), vs 8 independent adapters.

Reports recovery + byte savings for dictionary sizes k=1,2,3 sources (Pareto).
Physical GPU1 only.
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

spec = importlib.util.spec_from_file_location("mh", ROOT / "scripts/math_frc_experiment.py")
mh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mh)

TASKS = ["add3", "add4", "mul22", "div2", "chain", "sub3", "mixed", "reverse"]
SOURCE_SETS = {1: ["add3"], 2: ["add3", "mul22"], 3: ["add3", "mul22", "chain"]}


def svd_atoms(delta, rank):
    """Return list of (u[out], v[in]) rank-1 atoms from a weight delta."""
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    keep = min(rank, int((s > 1e-8).sum().item()))
    return [(u[:, i].contiguous(), vh[i, :].contiguous()) for i in range(keep)]


def build_dictionary(deltas, sources, rank, modules):
    """D[m] = design matrix [out*in, n_atoms]; atoms[m] = list of (u,v)."""
    D, atoms = {}, {}
    for m in modules:
        cols, ats = [], []
        for s in sources:
            for (u, v) in svd_atoms(deltas[s][m], rank):
                cols.append(torch.outer(u, v).reshape(-1))
                ats.append((u, v))
        D[m] = torch.stack(cols, dim=1).numpy().astype(np.float64)
        atoms[m] = ats
    return D, atoms


def fit_coefficients(D, delta, modules):
    rec, coeffs = {}, {}
    for m in modules:
        target = delta[m].float().reshape(-1).numpy().astype(np.float64)
        Dm = D[m]
        gram = Dm.T @ Dm
        rhs = Dm.T @ target
        gram += 1e-8 * np.eye(gram.shape[0])
        c = np.linalg.solve(gram, rhs)
        coeffs[m] = c
        rec[m] = torch.from_numpy((Dm @ c).reshape(delta[m].shape)).float()
    return rec, coeffs


def lora_bytes(rank, modules, deltas, n_tasks):
    """bf16 LoRA factor bytes for n_tasks independent rank-r adapters."""
    per = sum(rank * (deltas[TASKS[0]][m].shape[0] + deltas[TASKS[0]][m].shape[1]) for m in modules)
    return per * n_tasks * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-source", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--res-rank", type=int, default=2)
    ap.add_argument("--res-steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--solo-rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    seeds = [13, 42, 123]
    # average solo deltas across seeds? use seed 13 deltas + average solo_acc
    deltas = {t: torch.load(args.exp_source / "seed_13" / f"delta_{t}.pt", weights_only=True) for t in TASKS}
    solo_acc = {}
    for t in TASKS:
        accs = [json.loads((args.exp_source / f"seed_{s}" / "truth.json").read_text())["solo_acc"][t] for s in seeds]
        solo_acc[t] = float(np.mean(accs))
    modules = sorted(deltas[TASKS[0]].keys())

    composed = mh.build_composed()
    tok = composed.tokenizer
    from scfc_select_v2.evaluate import install_deltas
    data_path = args.exp_source / "seed_13" / "data.json"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing saved seed-13 data: {data_path}")
    data = json.loads(data_path.read_text())
    feats = {t: mh.make_features(data[t]["train"], tok) for t in TASKS}

    independent_bytes = lora_bytes(args.solo_rank, modules, deltas, len(TASKS))
    results = {}
    for k, sources in SOURCE_SETS.items():
        D, atoms = build_dictionary(deltas, sources, args.solo_rank, modules)
        n_atoms = len(atoms[modules[0]])
        # dictionary bytes: atoms stored once (u[out]+v[in]) bf16
        dict_bytes = sum(n_atoms * (deltas[TASKS[0]][m].shape[0] + deltas[TASKS[0]][m].shape[1]) for m in modules) * 2
        residual_bytes = lora_bytes(args.res_rank, modules, deltas, len(TASKS))
        coeff_bytes = len(TASKS) * n_atoms * len(modules) * 4  # float32
        scfc_bytes = dict_bytes + residual_bytes + coeff_bytes
        recovery = {}
        for t in TASKS:
            rec, coeffs = fit_coefficients(D, deltas[t], modules)
            install_deltas(composed, "parent", rec)
            mh.train_slot(composed, feats[t], "residual", args.res_steps, args.batch, args.lr, args.res_rank)
            res = mh.extract_delta(composed, "residual")
            composed.remove_slot("residual"); composed.remove_slot("parent")
            combined = {m: rec[m] + res[m] for m in modules}
            acc = mh.eval_delta(composed, data[t]["test"], combined)
            recovery[t] = acc / solo_acc[t] if solo_acc[t] > 1e-9 else 0.0
        results[k] = {
            "sources": sources, "n_atoms_per_module": n_atoms,
            "mean_recovery": float(np.mean(list(recovery.values()))),
            "min_recovery": float(np.min(list(recovery.values()))),
            "recovery_per_task": recovery,
            "independent_bytes": independent_bytes, "scfc_bytes": scfc_bytes,
            "dict_bytes": dict_bytes, "residual_bytes": residual_bytes, "coeff_bytes": coeff_bytes,
            "byte_savings_pct": float(100 * (1 - scfc_bytes / independent_bytes)),
        }
        print(json.dumps({"event": "dict_done", "k": k, "mean_recovery": results[k]["mean_recovery"],
                          "byte_savings_pct": results[k]["byte_savings_pct"]}), flush=True)
    results["elapsed_seconds"] = time.perf_counter() - t0
    (out / "amortization.json").write_text(json.dumps(results, indent=2))

    L = ["# SCFC 共享字典摊销测试（兼容数学任务）\n",
         f"机制：共享字典 D（k 源任务 SVD 原子，存一次）+ 每任务 lstsq 系数 + rank{args.res_rank} 残差。种子 solo_acc 平均。耗时 {results['elapsed_seconds']:.0f}s。\n",
         f"独立 LoRA 总字节（8 任务 rank{args.solo_rank}）：{independent_bytes:,}\n",
         "## 字典规模 vs recovery vs 字节（Pareto）\n",
         "| k源 | 原子/模块 | 平均recovery | 最低recovery | SCFC字节 | 省字节% |",
         "|---|---|---|---|---|---|"]
    for k in SOURCE_SETS:
        r = results[k]
        L.append(f"| {k} | {r['n_atoms_per_module']} | {r['mean_recovery']:.4f} | {r['min_recovery']:.4f} | {r['scfc_bytes']:,} | {r['byte_savings_pct']:.1f}% |")
    L.append("\n## 每任务 recovery（k=3）\n| task | recovery |\n|---|---|")
    for t in TASKS:
        L.append(f"| {t} | {results[3]['recovery_per_task'][t]:.4f} |")
    L.append("\n## 判读\n")
    r3 = results[3]
    if r3["mean_recovery"] > 0.9 and r3["byte_savings_pct"] > 10:
        L.append(f"- **机制在兼容任务成立**：共享字典+小残差平均 recovery {r3['mean_recovery']:.3f}（保 F1），摊销省字节 {r3['byte_savings_pct']:.1f}%。")
        L.append("- 即 SCFC 的'共享基+系数+残差'在功能兼容任务上既保精度又省参数；NER 失败源于 schema 不相交，非机制本身。")
    elif r3["byte_savings_pct"] > 10:
        L.append(f"- 省字节 {r3['byte_savings_pct']:.1f}% 但 recovery {r3['mean_recovery']:.3f} 偏低；精度-成本权衡需调字典/残差。")
    else:
        L.append(f"- 摊销省字节仅 {r3['byte_savings_pct']:.1f}%，recovery {r3['mean_recovery']:.3f}；机制优势不明显。")
    L.append("\n局限：参数空间投影（非函数空间）；数学兼容任务（非 IE）；字典源选择影响结果；单 seed 字典+平均 solo_acc。")
    (out / "AMORTIZATION_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({k: {"mean_recovery": round(results[k]["mean_recovery"], 4),
                          "byte_savings_pct": round(results[k]["byte_savings_pct"], 1)} for k in SOURCE_SETS}, indent=2))


if __name__ == "__main__":
    main()