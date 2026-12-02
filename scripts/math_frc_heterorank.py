#!/usr/bin/env python3
"""Heterogeneous-rank test of FRC parameterization invariance vs parameter cosine.

Each task's solo adapter is trained at a DIFFERENT rank (4/8/16 mix). Parameter
cosine of full weight deltas can be distorted by rank mismatch (a rank-4 delta
cannot span a rank-16 delta's directions even for the same task); FRC measures
function and should be rank-invariant. Tests whether FRC beats parameter cosine
under heterogeneity (vs the homogeneous rank-8 tie).

Ground truth: tight-budget (rank2/100) sharing recovery, recomputed with the
heterogeneous solo adapters. Physical GPU1 only.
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("mh", ROOT / "scripts/math_frc_experiment.py")
mh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mh)

TASKS = ["add3", "add4", "mul22", "div2", "chain", "sub3", "mixed", "reverse"]
RANKS = {"add3": 4, "add4": 16, "mul22": 8, "div2": 4, "chain": 16, "sub3": 8, "mixed": 4, "reverse": 16}
OPAIRS = [f"{a}->{b}" for a in TASKS for b in TASKS if a != b]
UPAIRS = [(a, b) for i, a in enumerate(TASKS) for b in TASKS[i + 1:]]
MATH_CAL = ROOT / "specs/calibration_math.jsonl"


def flat(d):
    return torch.cat([d[m].reshape(-1) for m in sorted(d)])


def run_seed(out, seed, solo_steps, res_rank, res_steps, batch, lr):
    sd = out / f"seed_{seed}"; sd.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    data = {t: {"train": mh.gen_task(t, 1200, seed=seed * 100 + hash(t) % 97),
                "test": mh.gen_task(t, 300, seed=seed * 100 + hash(t) % 97 + 1)} for t in TASKS}
    (sd / "data.json").write_text(json.dumps(data))
    composed = mh.build_composed()
    tok = composed.tokenizer
    from scfc_select_v2.evaluate import install_deltas

    # solo adapters at heterogeneous ranks
    deltas, solo_acc, feats = {}, {}, {}
    for t in TASKS:
        feats[t] = mh.make_features(data[t]["train"], tok)
        mh.train_slot(composed, feats[t], "solo", solo_steps, batch, lr, RANKS[t])
        d = mh.extract_delta(composed, "solo"); composed.remove_slot("solo")
        torch.save(d, sd / f"delta_{t}.pt")
        deltas[t] = d
        solo_acc[t] = mh.eval_delta(composed, data[t]["test"], d)
        print(json.dumps({"event": "solo", "seed": seed, "task": t, "rank": RANKS[t], "acc": solo_acc[t]}), flush=True)

    # tight sharing recovery FIRST (pristine model, no JVP bank clones slowing generation)
    recovery = {}
    for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        install_deltas(composed, "parent", deltas[a])
        mh.train_slot(composed, feats[b_], "residual", res_steps, batch, lr, res_rank)
        res = mh.extract_delta(composed, "residual")
        composed.remove_slot("residual"); composed.remove_slot("parent")
        combined = {m: deltas[a][m] + res[m] for m in composed.modules}
        acc = mh.eval_delta(composed, data[b_]["test"], combined)
        k = f"{a}->{b_}"
        recovery[k] = acc / solo_acc[b_] if solo_acc[b_] > 1e-9 else 0.0
        (sd / "truth.json").write_text(json.dumps({"solo_acc": solo_acc, "ranks": RANKS, "recovery": recovery}))
    print(json.dumps({"event": "sharing_done", "seed": seed, "n": len(recovery)}), flush=True)

    # FRC math + parameter cosine (create JVP bank AFTER sharing)
    from scfc_select_v3.jvp_signatures import JVPSignatureBank
    bank = JVPSignatureBank(composed, sd / "jvp_cache", calibration_path=str(MATH_CAL))
    phi = {}
    for t in TASKS:
        sig = bank.delta_signatures(deltas[t])
        phi[t] = torch.cat([sig[k].detach().float().cpu().reshape(-1) for k in sorted(sig)])
    P = {"frc_math": {}, "parameter": {}}
    for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        k = f"{a}->{b_}"
        P["frc_math"][k] = mh.cosine(phi[a], phi[b_])
        P["parameter"][k] = mh.cosine(flat(deltas[a]), flat(deltas[b_]))
    (sd / "predictors.json").write_text(json.dumps(P, indent=2))

    Yo = np.array([recovery[k] for k in OPAIRS])
    sym = {(a, b): (recovery[f"{a}->{b}"] + recovery[f"{b}->{a}"]) / 2 for a, b in UPAIRS}
    Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
    Z = np.array([solo_acc[k.split("->")[0]] for k in OPAIRS])
    ana = {"seed": seed, "recovery_std_u": float(Yu.std()), "unordered": {}, "partial": {}}
    for n, vals in P.items():
        ana["unordered"][n] = mh.corr([vals[f"{a}->{b}"] for a, b in UPAIRS], Yu)[0]
        ana["partial"][n] = mh.partial([vals[k] for k in OPAIRS], Yo, Z)
    (sd / "analysis.json").write_text(json.dumps(ana, indent=2))
    print(json.dumps({"event": "seed_analysis", "seed": seed,
                      "unordered": {k: round(v, 3) for k, v in ana["unordered"].items()},
                      "partial": {k: round(v, 3) for k, v in ana["partial"].items()},
                      "rec_std_u": round(ana["recovery_std_u"], 3)}), flush=True)
    return ana, P, sym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", default="13,42,123")
    ap.add_argument("--solo-steps", type=int, default=300)
    ap.add_argument("--res-rank", type=int, default=2)
    ap.add_argument("--res-steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.perf_counter()
    all_ana, all_P, all_sym = [], [], []
    for s in seeds:
        ana, P, sym = run_seed(out, s, args.solo_steps, args.res_rank, args.res_steps, args.batch, args.lr)
        all_ana.append(ana); all_P.append(P); all_sym.append(sym)

    agg = {"seeds": seeds, "ranks": RANKS, "unordered_mean": {}, "unordered_std": {}, "partial_mean": {},
           "recovery_std_u_mean": float(np.mean([a["recovery_std_u"] for a in all_ana]))}
    for n in all_ana[0]["unordered"]:
        agg["unordered_mean"][n] = float(np.mean([a["unordered"][n] for a in all_ana]))
        agg["unordered_std"][n] = float(np.std([a["unordered"][n] for a in all_ana]))
        agg["partial_mean"][n] = float(np.mean([a["partial"][n] for a in all_ana]))
    rng = np.random.default_rng(0); diffs = []
    for _ in range(5000):
        ds = []
        for P, sym in zip(all_P, all_sym):
            Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
            idx = rng.integers(0, len(Yu), len(Yu))
            xf = np.array([P["frc_math"][f"{a}->{b}"] for a, b in UPAIRS])[idx]
            xp = np.array([P["parameter"][f"{a}->{b}"] for a, b in UPAIRS])[idx]
            rf = spearmanr(xf, Yu[idx]).correlation; rp = spearmanr(xp, Yu[idx]).correlation
            if np.isfinite(rf) and np.isfinite(rp):
                ds.append(rf - rp)
        if ds:
            diffs.append(np.mean(ds))
    d = np.array(diffs)
    agg["bootstrap_frc_minus_param"] = {"mean": float(d.mean()), "ci_low": float(np.percentile(d, 2.5)),
                                        "ci_high": float(np.percentile(d, 97.5)), "p_gt0": float((d > 0).mean())}
    agg["elapsed_seconds"] = time.perf_counter() - t0
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2))

    L = ["# 异构 rank 对照：FRC 参数化不变性 vs 参数 cosine\n",
         f"各任务 rank：{RANKS}。FRC 数学探针；紧预算(rank2/100) recovery。种子 {seeds}。耗时 {agg['elapsed_seconds']:.0f}s。\n",
         "## 跨种子平均 Spearman（无序）\n",
         "| 预测变量 | 异构rank均值±std | 偏相关(控源) | 同构rank8参考 |",
         "|---|---|---|---|"]
    homo = {"frc_math": 0.661, "parameter": 0.668}
    for n in agg["unordered_mean"]:
        L.append(f"| {n} | {agg['unordered_mean'][n]:+.3f}±{agg['unordered_std'][n]:.3f} | {agg['partial_mean'][n]:+.3f} | {homo.get(n,float('nan')):+.3f} |")
    b = agg["bootstrap_frc_minus_param"]
    L.append(f"\n## bootstrap FRC−参数（异构，无序）\n均值 {b['mean']:+.3f}，CI [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]，P(FRC>参数)={b['p_gt0']:.3f}\n")
    L.append("## 各种子\n| seed | FRC异构 | 参数异构 | FRC偏相关 | 参数偏相关 | recovery std |")
    L.append("|---|---|---|---|---|---|")
    for a in all_ana:
        L.append(f"| {a['seed']} | {a['unordered']['frc_math']:+.3f} | {a['unordered']['parameter']:+.3f} | {a['partial']['frc_math']:+.3f} | {a['partial']['parameter']:+.3f} | {a['recovery_std_u']:.3f} |")
    L.append("\n## 判读\n")
    fh = agg["unordered_mean"]["frc_math"]; ph = agg["unordered_mean"]["parameter"]
    L.append(f"- 异构 rank：FRC {fh:+.3f} vs 参数 {ph:+.3f}（同构 rank8 时 FRC 0.661 ≈ 参数 0.668）。")
    if b["ci_low"] > 0:
        L.append(f"- **FRC 在异构 rank 下显著优于参数 cosine**（CI 排除 0，P={b['p_gt0']:.3f}）：参数化不变性是 FRC 的真实独特价值。")
    elif b["p_gt0"] > 0.8 and fh > ph + 0.05:
        L.append(f"- FRC 方向上优于参数 cosine（P={b['p_gt0']:.3f}），异构下参数 cosine 退化；支持 FRC 不变性价值，但 CI 含 0。")
    elif abs(fh - ph) < 0.05:
        L.append("- 异构下 FRC 与参数 cosine 仍接近；参数 cosine(full delta) 本身对 rank 较稳健，FRC 不变性优势不明显。")
    else:
        L.append(f"- 异构下参数 cosine({ph:+.3f}) vs FRC({fh:+.3f})；见 bootstrap。")
    L.append("\n注：参数 cosine 用的是 full weight delta（d×k，与 rank 无关的形状），故对 rank 本就部分稳健；真正的参数化敏感在低秩因子 cosine。本实验测 full-delta 版本。")
    L.append("\n局限：合成算术、3 种子、紧预算；rank 集 {4,8,16}。")
    (out / "HETERORANK_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"unordered_mean": {k: round(v, 3) for k, v in agg["unordered_mean"].items()},
                      "partial_mean": {k: round(v, 3) for k, v in agg["partial_mean"].items()},
                      "bootstrap_frc_param": agg["bootstrap_frc_minus_param"],
                      "elapsed_s": agg["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()