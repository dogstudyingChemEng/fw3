#!/usr/bin/env python3
"""Tighten the residual sharing budget to spread recovery variance and raise power.

Reuses the expanded run's solo adapters (delta_*.pt), predictors.json and solo
accuracy; only recomputes the sharing ground truth with a WEAK residual
(rank 2, 100 steps) so recovery depends more on parent compatibility. Then
re-correlates (ordered/unordered/partial controlling source acc) and pools a
bootstrap FRC-vs-gradient across seeds. Compares recovery variance vs the
generous-budget (rank4/200) run.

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


def run_seed(source_seed_dir, out, seed, res_rank, res_steps, batch, lr):
    sd = out / f"seed_{seed}"
    sd.mkdir(parents=True, exist_ok=True)
    data = json.loads((source_seed_dir / "data.json").read_text())
    P = json.loads((source_seed_dir / "predictors.json").read_text())
    solo_acc = json.loads((source_seed_dir / "truth.json").read_text())["solo_acc"]
    deltas = {t: torch.load(source_seed_dir / f"delta_{t}.pt", weights_only=True) for t in TASKS}

    composed = mh.build_composed()
    tok = composed.tokenizer
    from scfc_select_v2.evaluate import install_deltas
    feats = {t: mh.make_features(data[t]["train"], tok) for t in TASKS}

    sharing_acc, recovery = {}, {}
    for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        install_deltas(composed, "parent", deltas[a])
        mh.train_slot(composed, feats[b_], "residual", res_steps, batch, lr, res_rank)
        res = mh.extract_delta(composed, "residual")
        composed.remove_slot("residual"); composed.remove_slot("parent")
        combined = {m: deltas[a][m] + res[m] for m in composed.modules}
        acc = mh.eval_delta(composed, data[b_]["test"], combined)
        k = f"{a}->{b_}"
        sharing_acc[k] = acc
        recovery[k] = acc / solo_acc[b_] if solo_acc[b_] > 1e-9 else 0.0
        (sd / "truth.json").write_text(json.dumps({"solo_acc": solo_acc, "sharing_acc": sharing_acc,
                                                   "recovery": recovery,
                                                   "config": {"res_rank": res_rank, "res_steps": res_steps}}))
    Yo = np.array([recovery[k] for k in OPAIRS])
    sym = {(a, b): (recovery[f"{a}->{b}"] + recovery[f"{b}->{a}"]) / 2 for a, b in UPAIRS}
    Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
    Z = np.array([solo_acc[k.split("->")[0]] for k in OPAIRS])
    ana = {"seed": seed, "recovery_std_ordered": float(Yo.std()), "recovery_std_unordered": float(Yu.std()),
           "recovery_min": float(Yo.min()), "recovery_max": float(Yo.max()),
           "ordered": {}, "unordered": {}, "partial": {}}
    for n, vals in P.items():
        xo = [vals[k] for k in OPAIRS]; xu = [vals[f"{a}->{b}"] for a, b in UPAIRS]
        ana["ordered"][n] = mh.corr(xo, Yo)[0]
        ana["unordered"][n] = mh.corr(xu, Yu)[0]
        if n not in ("source_acc", "source_norm"):
            ana["partial"][n] = mh.partial(xo, Yo, Z)
    (sd / "analysis.json").write_text(json.dumps(ana, indent=2))
    print(json.dumps({"event": "seed_analysis", "seed": seed,
                      "unordered": {k: round(v, 3) for k, v in ana["unordered"].items()},
                      "partial_frc": round(ana["partial"].get("frc", float("nan")), 3),
                      "partial_grad": round(ana["partial"].get("gradient_cos", float("nan")), 3),
                      "rec_std_u": round(ana["recovery_std_unordered"], 3),
                      "rec_range": [round(ana["recovery_min"], 3), round(ana["recovery_max"], 3)]}), flush=True)
    return ana, P, sym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path, help="expanded run dir with seed_*/")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", default="13,42,123")
    ap.add_argument("--res-rank", type=int, default=2)
    ap.add_argument("--res-steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.perf_counter()
    all_ana, all_P, all_sym = [], [], []
    for seed in seeds:
        ana, P, sym = run_seed(args.source / f"seed_{seed}", out, seed, args.res_rank, args.res_steps, args.batch, args.lr)
        all_ana.append(ana); all_P.append(P); all_sym.append(sym)

    names = list(all_ana[0]["unordered"].keys())
    agg = {"seeds": seeds, "res_rank": args.res_rank, "res_steps": args.res_steps,
           "unordered_mean": {}, "unordered_std": {}, "partial_mean": {}, "ordered_mean": {},
           "recovery_std_unordered_mean": float(np.mean([a["recovery_std_unordered"] for a in all_ana]))}
    for n in names:
        agg["unordered_mean"][n] = float(np.mean([a["unordered"][n] for a in all_ana]))
        agg["unordered_std"][n] = float(np.std([a["unordered"][n] for a in all_ana]))
        agg["ordered_mean"][n] = float(np.mean([a["ordered"][n] for a in all_ana]))
        if n in all_ana[0]["partial"]:
            agg["partial_mean"][n] = float(np.mean([a["partial"][n] for a in all_ana]))
    rng = np.random.default_rng(0); diffs_f_g, diffs_f_p = [], []
    for _ in range(5000):
        dfg, dfp = [], []
        for P, sym in zip(all_P, all_sym):
            Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
            idx = rng.integers(0, len(Yu), len(Yu))
            fu = np.array([P["frc"][f"{a}->{b}"] for a, b in UPAIRS])[idx]
            gu = np.array([P["gradient_cos"][f"{a}->{b}"] for a, b in UPAIRS])[idx]
            pu = np.array([P["parameter"][f"{a}->{b}"] for a, b in UPAIRS])[idx]
            rf = spearmanr(fu, Yu[idx]).correlation
            rg = spearmanr(gu, Yu[idx]).correlation
            rp = spearmanr(pu, Yu[idx]).correlation
            if np.isfinite(rf) and np.isfinite(rg):
                dfg.append(rf - rg)
            if np.isfinite(rf) and np.isfinite(rp):
                dfp.append(rf - rp)
        if dfg:
            diffs_f_g.append(np.mean(dfg))
        if dfp:
            diffs_f_p.append(np.mean(dfp))
    def summ(d):
        d = np.array(d)
        return {"mean": float(d.mean()), "ci_low": float(np.percentile(d, 2.5)),
                "ci_high": float(np.percentile(d, 97.5)), "p_gt0": float((d > 0).mean())}
    agg["bootstrap_frc_minus_gradient"] = summ(diffs_f_g)
    agg["bootstrap_frc_minus_parameter"] = summ(diffs_f_p)
    agg["elapsed_seconds"] = time.perf_counter() - t0
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2))

    L = ["# 收紧残差预算（rank%d / %d步）：拉开 recovery 方差\n" % (args.res_rank, args.res_steps),
         f"复用扩展实验 solo 适配器+预测变量；种子 {seeds}；8 任务/28 无序对。GPU1。耗时 {agg['elapsed_seconds']:.0f}s。\n",
         f"**recovery 方差（无序 std 均值）：{agg['recovery_std_unordered_mean']:.3f}**（宽松 rank4/200 版约 0.04）。\n",
         "## 跨种子平均 Spearman\n",
         "| 预测变量 | 有序均值 | 无序均值±std | 偏相关(控源)均值 |",
         "|---|---|---|---|"]
    for n in names:
        L.append(f"| {n} | {agg['ordered_mean'][n]:+.3f} | {agg['unordered_mean'][n]:+.3f}±{agg['unordered_std'][n]:.3f} | {agg['partial_mean'].get(n,float('nan')):+.3f} |")
    bg = agg["bootstrap_frc_minus_gradient"]; bp = agg["bootstrap_frc_minus_parameter"]
    L.append(f"\n## 池化 bootstrap（无序，5000）\n")
    L.append(f"- FRC−梯度：均值 {bg['mean']:+.3f}，CI [{bg['ci_low']:+.3f}, {bg['ci_high']:+.3f}]，P(>0)={bg['p_gt0']:.3f}")
    L.append(f"- FRC−参数：均值 {bp['mean']:+.3f}，CI [{bp['ci_low']:+.3f}, {bp['ci_high']:+.3f}]，P(>0)={bp['p_gt0']:.3f}\n")
    L.append("## 各种子\n| seed | FRC无序 | 梯度无序 | 参数无序 | FRC偏相关 | recovery std | range |")
    L.append("|---|---|---|---|---|---|---|")
    for a in all_ana:
        L.append(f"| {a['seed']} | {a['unordered']['frc']:+.3f} | {a['unordered']['gradient_cos']:+.3f} | {a['unordered']['parameter']:+.3f} | {a['partial'].get('frc',float('nan')):+.3f} | {a['recovery_std_unordered']:.3f} | [{a['recovery_min']:.2f},{a['recovery_max']:.2f}] |")
    L.append("\n## 判读\n")
    fu = agg["unordered_mean"]["frc"]; gu = agg["unordered_mean"]["gradient_cos"]; pu = agg["unordered_mean"]["parameter"]
    if bg["ci_low"] > 0:
        L.append(f"- **FRC>梯度 统计显著**（CI 排除 0，P={bg['p_gt0']:.3f}）。FRC {fu:+.3f} vs 梯度 {gu:+.3f}。")
    elif bg["p_gt0"] > 0.9:
        L.append(f"- FRC>梯度 强方向支持（P={bg['p_gt0']:.3f}）但 CI 仍含 0。")
    else:
        L.append(f"- FRC({fu:+.3f}) vs 梯度({gu:+.3f})，P={bg['p_gt0']:.3f}，CI [{bg['ci_low']:+.3f},{bg['ci_high']:+.3f}]。")
    L.append(f"- FRC vs 参数 cosine：参数 {pu:+.3f}，FRC−参数 P(>0)={bp['p_gt0']:.3f}。")
    L.append(f"- 方差是否拉开：无序 std {agg['recovery_std_unordered_mean']:.3f}（对比宽松版 ~0.04）。")
    (out / "TIGHT_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"unordered_mean": {k: round(v, 3) for k, v in agg["unordered_mean"].items()},
                      "partial_mean": {k: round(v, 3) for k, v in agg["partial_mean"].items()},
                      "recovery_std_u": round(agg["recovery_std_unordered_mean"], 3),
                      "bootstrap_frc_grad": bg, "bootstrap_frc_param": bp,
                      "elapsed_s": agg["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()