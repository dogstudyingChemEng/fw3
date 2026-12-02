#!/usr/bin/env python3
"""Task-related probe FRC: replace generic English calibration with math probes.

Tests whether FRC's gap to parameter cosine was partly due to task-IRRELEVANT
calibration. Recomputes FRC signatures using 256 math word-problem probes
(specs/calibration_math.jsonl), reusing the expanded run's solo adapters and the
tight-budget (rank2/100) recovery ground truth. Compares FRC-math vs FRC-generic
vs parameter cosine vs gradient, with pooled bootstrap.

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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("mh", ROOT / "scripts/math_frc_experiment.py")
mh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mh)

TASKS = ["add3", "add4", "mul22", "div2", "chain", "sub3", "mixed", "reverse"]
OPAIRS = [f"{a}->{b}" for a in TASKS for b in TASKS if a != b]
UPAIRS = [(a, b) for i, a in enumerate(TASKS) for b in TASKS[i + 1:]]
MATH_CAL = ROOT / "specs/calibration_math.jsonl"


def run_seed(exp_seed, tight_seed, out, seed):
    sd = out / f"seed_{seed}"; sd.mkdir(parents=True, exist_ok=True)
    deltas = {t: torch.load(exp_seed / f"delta_{t}.pt", weights_only=True) for t in TASKS}
    prior = json.loads((exp_seed / "predictors.json").read_text())  # frc-generic, parameter, gradient
    recovery = json.loads((tight_seed / "truth.json").read_text())["recovery"]
    solo_acc = json.loads((tight_seed / "truth.json").read_text())["solo_acc"]

    composed = mh.build_composed()
    from scfc_select_v3.jvp_signatures import JVPSignatureBank
    bank = JVPSignatureBank(composed, sd / "jvp_cache_math", calibration_path=str(MATH_CAL))
    phi = {}
    for t in TASKS:
        sig = bank.delta_signatures(deltas[t])
        phi[t] = torch.cat([sig[k].detach().float().cpu().reshape(-1) for k in sorted(sig)])
        print(json.dumps({"event": "frc_math", "seed": seed, "task": t, "norm": float(phi[t].norm())}), flush=True)

    P = {"frc_math": {}, "frc_generic": prior["frc"], "parameter": prior["parameter"],
         "gradient_cos": prior["gradient_cos"], "source_acc": prior["source_acc"]}
    for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        P["frc_math"][f"{a}->{b_}"] = mh.cosine(phi[a], phi[b_])
    (sd / "predictors.json").write_text(json.dumps(P, indent=2))

    Yo = np.array([recovery[k] for k in OPAIRS])
    sym = {(a, b): (recovery[f"{a}->{b}"] + recovery[f"{b}->{a}"]) / 2 for a, b in UPAIRS}
    Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
    Z = np.array([solo_acc[k.split("->")[0]] for k in OPAIRS])
    ana = {"seed": seed, "ordered": {}, "unordered": {}, "partial": {}}
    for n, vals in P.items():
        xo = [vals[k] for k in OPAIRS]; xu = [vals[f"{a}->{b}"] for a, b in UPAIRS]
        ana["ordered"][n] = mh.corr(xo, Yo)[0]
        ana["unordered"][n] = mh.corr(xu, Yu)[0]
        if n != "source_acc":
            ana["partial"][n] = mh.partial(xo, Yo, Z)
    (sd / "analysis.json").write_text(json.dumps(ana, indent=2))
    print(json.dumps({"event": "seed_analysis", "seed": seed,
                      "unordered": {k: round(v, 3) for k, v in ana["unordered"].items()},
                      "partial": {k: round(v, 3) for k, v in ana["partial"].items()}}), flush=True)
    return ana, P, sym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-source", required=True, type=Path, help="expanded run dir (solo deltas + generic predictors)")
    ap.add_argument("--tight-source", required=True, type=Path, help="tight-budget run dir (recovery truth)")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", default="13,42,123")
    args = ap.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.perf_counter()
    all_ana, all_P, all_sym = [], [], []
    for s in seeds:
        ana, P, sym = run_seed(args.exp_source / f"seed_{s}", args.tight_source / f"seed_{s}", out, s)
        all_ana.append(ana); all_P.append(P); all_sym.append(sym)

    names = list(all_ana[0]["unordered"].keys())
    agg = {"seeds": seeds, "unordered_mean": {}, "unordered_std": {}, "partial_mean": {}, "ordered_mean": {}}
    for n in names:
        agg["unordered_mean"][n] = float(np.mean([a["unordered"][n] for a in all_ana]))
        agg["unordered_std"][n] = float(np.std([a["unordered"][n] for a in all_ana]))
        agg["ordered_mean"][n] = float(np.mean([a["ordered"][n] for a in all_ana]))
        if n in all_ana[0]["partial"]:
            agg["partial_mean"][n] = float(np.mean([a["partial"][n] for a in all_ana]))

    def boot(key_a, key_b):
        rng = np.random.default_rng(0); diffs = []
        for _ in range(5000):
            ds = []
            for P, sym in zip(all_P, all_sym):
                Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
                idx = rng.integers(0, len(Yu), len(Yu))
                xa = np.array([P[key_a][f"{a}->{b}"] for a, b in UPAIRS])[idx]
                xb = np.array([P[key_b][f"{a}->{b}"] for a, b in UPAIRS])[idx]
                ra = spearmanr(xa, Yu[idx]).correlation; rb = spearmanr(xb, Yu[idx]).correlation
                if np.isfinite(ra) and np.isfinite(rb):
                    ds.append(ra - rb)
            if ds:
                diffs.append(np.mean(ds))
        d = np.array(diffs)
        return {"mean": float(d.mean()), "ci_low": float(np.percentile(d, 2.5)),
                "ci_high": float(np.percentile(d, 97.5)), "p_gt0": float((d > 0).mean())}
    agg["bootstrap_frcmath_minus_parameter"] = boot("frc_math", "parameter")
    agg["bootstrap_frcmath_minus_gradient"] = boot("frc_math", "gradient_cos")
    agg["bootstrap_frcmath_minus_frcgeneric"] = boot("frc_math", "frc_generic")
    agg["elapsed_seconds"] = time.perf_counter() - t0
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2))

    L = ["# 任务相关探针 FRC（数学校准句）vs 通用探针 vs 参数 cosine\n",
         f"校准：specs/calibration_math.jsonl（256 数学应用题）。复用 solo 适配器 + 紧预算(rank2/100) recovery。种子 {seeds}。耗时 {agg['elapsed_seconds']:.0f}s。\n",
         "## 跨种子平均 Spearman（无序）\n",
         "| 预测变量 | 无序均值±std | 偏相关(控源) |",
         "|---|---|---|"]
    for n in names:
        L.append(f"| {n} | {agg['unordered_mean'][n]:+.3f}±{agg['unordered_std'][n]:.3f} | {agg['partial_mean'].get(n,float('nan')):+.3f} |")
    L.append("\n## 池化 bootstrap（无序，5000）\n")
    for label, key in [("FRC_math − 参数", "bootstrap_frcmath_minus_parameter"),
                       ("FRC_math − 梯度", "bootstrap_frcmath_minus_gradient"),
                       ("FRC_math − FRC_generic", "bootstrap_frcmath_minus_frcgeneric")]:
        b = agg[key]
        L.append(f"- {label}：均值 {b['mean']:+.3f}，CI [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]，P(>0)={b['p_gt0']:.3f}")
    L.append("\n## 各种子无序相关\n| seed | FRC_math | FRC_generic | 参数 | 梯度 |")
    L.append("|---|---|---|---|---|")
    for a in all_ana:
        u = a["unordered"]
        L.append(f"| {a['seed']} | {u['frc_math']:+.3f} | {u['frc_generic']:+.3f} | {u['parameter']:+.3f} | {u['gradient_cos']:+.3f} |")
    fm = agg["unordered_mean"]["frc_math"]; fg = agg["unordered_mean"]["frc_generic"]; pu = agg["unordered_mean"]["parameter"]
    L.append("\n## 判读\n")
    L.append(f"- FRC_math {fm:+.3f} vs FRC_generic {fg:+.3f} vs 参数 {pu:+.3f}。")
    if fm > fg + 0.05:
        L.append("- 任务相关探针提升了 FRC（缩小与参数 cosine 差距）。")
    else:
        L.append("- 任务相关探针未明显提升 FRC；通用探针并非主要瓶颈。")
    bp = agg["bootstrap_frcmath_minus_parameter"]
    if bp["ci_low"] > 0:
        L.append(f"- FRC_math 显著超过参数 cosine（P={bp['p_gt0']:.3f}）。")
    elif bp["p_gt0"] > 0.5:
        L.append(f"- FRC_math 方向上优于参数 cosine（P={bp['p_gt0']:.3f}）但 CI 含 0。")
    else:
        L.append(f"- 参数 cosine 仍优于 FRC_math（FRC_math−参数 P(>0)={bp['p_gt0']:.3f}）。")
    (out / "TASKPROBE_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"unordered_mean": {k: round(v, 3) for k, v in agg["unordered_mean"].items()},
                      "partial_mean": {k: round(v, 3) for k, v in agg["partial_mean"].items()},
                      "boot_math_param": agg["bootstrap_frcmath_minus_parameter"],
                      "boot_math_generic": agg["bootstrap_frcmath_minus_frcgeneric"],
                      "elapsed_s": agg["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()