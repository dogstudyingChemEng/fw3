#!/usr/bin/env python3
"""Expanded math multi-task robustness: 8 functionally-diverse tasks x 3 seeds.

Tasks span addition family (add3/add4), mul/div, multi-step (chain/chain3),
order-of-ops (mixed), and a functionally distant anchor (reverse) to spread
recovery variance. Per-seed Spearman (ordered/unordered/partial controlling
source accuracy) + cross-seed aggregation and pooled bootstrap FRC-vs-gradient.

Reuses helpers from math_frc_experiment.py. Physical GPU1 only.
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


def run_seed(out, seed, solo_steps, res_steps, batch, lr, solo_rank, res_rank):
    torch.manual_seed(seed)
    np.random.seed(seed)
    sd = out / f"seed_{seed}"
    sd.mkdir(parents=True, exist_ok=True)
    data = {t: {"train": mh.gen_task(t, 1200, seed=seed * 100 + mh.stable_task_seed(t, 97)),
                "test": mh.gen_task(t, 300, seed=seed * 100 + mh.stable_task_seed(t, 97) + 1)} for t in TASKS}
    (sd / "data.json").write_text(json.dumps(data))
    composed = mh.build_composed()
    tok = composed.tokenizer

    # solo
    solo_acc, deltas = {}, {}
    for t in TASKS:
        feats = mh.make_features(data[t]["train"], tok)
        mh.train_slot(composed, feats, "solo", solo_steps, batch, lr, solo_rank)
        d = mh.extract_delta(composed, "solo")
        composed.remove_slot("solo")
        torch.save(d, sd / f"delta_{t}.pt")
        solo_acc[t] = mh.eval_delta(composed, data[t]["test"], d)
        deltas[t] = d
        print(json.dumps({"event": "solo", "seed": seed, "task": t, "acc": solo_acc[t]}), flush=True)

    # predictors
    from scfc_select_v3.jvp_signatures import JVPSignatureBank
    bank = mh.JVPSignatureBank(composed, sd / "jvp_cache") if hasattr(mh, "JVPSignatureBank") else JVPSignatureBank(composed, sd / "jvp_cache")
    keys = [k for k in composed.modules if k.endswith(("q_proj", "v_proj"))]
    phi, norms, grad = {}, {}, {}
    for t in TASKS:
        sig = bank.delta_signatures(deltas[t])
        phi[t] = torch.cat([sig[k].detach().float().cpu().reshape(-1) for k in sorted(sig)])
        norms[t] = float(phi[t].norm())
        feats = mh.make_features(data[t]["train"][:64], tok)[:16]
        b = {k: v.to(composed.device) for k, v in mh.collate(feats, tok.pad_token_id).items()}
        weights = {k: composed.modules[k].base.weight for k in keys}
        saved = {k: w.requires_grad for k, w in weights.items()}
        for w in weights.values():
            w.requires_grad_(True); w.grad = None
        composed.model.eval()
        composed.model(**b).loss.backward()
        grad[t] = torch.cat([weights[k].grad.detach().float().cpu().reshape(-1) for k in keys])
        for k, w in weights.items():
            w.requires_grad_(saved[k]); w.grad = None
        print(json.dumps({"event": "pred", "seed": seed, "task": t, "norm": norms[t]}), flush=True)
    P = {n: {} for n in ("frc", "gradient_cos", "gradient_l1", "parameter", "source_acc", "source_norm")}
    for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        k = f"{a}->{b_}"
        P["frc"][k] = mh.cosine(phi[a], phi[b_])
        P["gradient_cos"][k] = mh.cosine(grad[a], grad[b_])
        P["gradient_l1"][k] = float((grad[a] - grad[b_]).abs().mean())
        P["parameter"][k] = mh.cosine(torch.cat([deltas[a][m].reshape(-1) for m in sorted(deltas[a])]),
                                      torch.cat([deltas[b_][m].reshape(-1) for m in sorted(deltas[b_])]))
        P["source_acc"][k] = solo_acc[a]
        P["source_norm"][k] = norms[a]
    (sd / "predictors.json").write_text(json.dumps(P, indent=2))

    # sharing truth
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
        (sd / "truth.json").write_text(json.dumps({"solo_acc": solo_acc, "sharing_acc": sharing_acc, "recovery": recovery}))
    print(json.dumps({"event": "truth_done", "seed": seed, "n": len(recovery)}), flush=True)

    # per-seed analysis
    Yo = np.array([recovery[k] for k in OPAIRS])
    sym = {(a, b): (recovery[f"{a}->{b}"] + recovery[f"{b}->{a}"]) / 2 for a, b in UPAIRS}
    Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
    Z = np.array([solo_acc[k.split("->")[0]] for k in OPAIRS])
    ana = {"seed": seed, "recovery_std_ordered": float(Yo.std()), "recovery_std_unordered": float(Yu.std()),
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
                      "rec_std_u": round(ana["recovery_std_unordered"], 3)}), flush=True)
    return ana, P, recovery, sym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", default="13,42,123")
    ap.add_argument("--solo-steps", type=int, default=300)
    ap.add_argument("--res-steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--solo-rank", type=int, default=8)
    ap.add_argument("--res-rank", type=int, default=4)
    args = ap.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.perf_counter()
    all_ana, all_P, all_sym = [], [], []
    for seed in seeds:
        ana, P, rec, sym = run_seed(out, seed, args.solo_steps, args.res_steps, args.batch, args.lr, args.solo_rank, args.res_rank)
        all_ana.append(ana); all_P.append(P); all_sym.append(sym)
        (out / "aggregate_partial.json").write_text(json.dumps(
            {"seeds_done": [a["seed"] for a in all_ana],
             "mean_unordered": {n: float(np.mean([a["unordered"][n] for a in all_ana])) for n in all_ana[0]["unordered"]},
             "mean_partial": {n: float(np.mean([a["partial"][n] for a in all_ana])) for n in all_ana[0]["partial"]}}, indent=2))

    # aggregate
    names = list(all_ana[0]["unordered"].keys())
    agg = {"seeds": seeds, "n_tasks": len(TASKS), "n_unordered": len(UPAIRS),
           "unordered_mean": {}, "unordered_std": {}, "partial_mean": {}, "partial_std": {},
           "ordered_mean": {}}
    for n in names:
        us = [a["unordered"][n] for a in all_ana]
        agg["unordered_mean"][n] = float(np.mean(us)); agg["unordered_std"][n] = float(np.std(us))
        agg["ordered_mean"][n] = float(np.mean([a["ordered"][n] for a in all_ana]))
        if n in all_ana[0]["partial"]:
            ps = [a["partial"][n] for a in all_ana]
            agg["partial_mean"][n] = float(np.mean(ps)); agg["partial_std"][n] = float(np.std(ps))
    # pooled bootstrap FRC - gradient (unordered), resampling pairs within each seed
    rng = np.random.default_rng(0); diffs = []
    for _ in range(5000):
        ds = []
        for P, sym in zip(all_P, all_sym):
            Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
            idx = rng.integers(0, len(Yu), len(Yu))
            fu = np.array([P["frc"][f"{a}->{b}"] for a, b in UPAIRS])[idx]
            gu = np.array([P["gradient_cos"][f"{a}->{b}"] for a, b in UPAIRS])[idx]
            rf = spearmanr(fu, Yu[idx]).correlation; rg = spearmanr(gu, Yu[idx]).correlation
            if np.isfinite(rf) and np.isfinite(rg):
                ds.append(rf - rg)
        if ds:
            diffs.append(np.mean(ds))
    diffs = np.array(diffs)
    agg["bootstrap_frc_minus_gradient_unordered"] = {
        "mean": float(diffs.mean()), "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)), "p_gt0": float((diffs > 0).mean())}
    agg["elapsed_seconds"] = time.perf_counter() - t0
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2))

    L = ["# 数学多任务扩展：8 任务 × 3 种子\n",
         f"任务 {TASKS}；种子 {seeds}；LLaMA-3.2-1B 生成式 QA。GPU1。耗时 {agg['elapsed_seconds']:.0f}s。\n",
         "## 跨种子平均 Spearman\n",
         "| 预测变量 | 有序均值 | 无序均值±std | 偏相关(控源)均值±std |",
         "|---|---|---|---|"]
    for n in names:
        pm = agg["partial_mean"].get(n, float("nan")); ps = agg["partial_std"].get(n, float("nan"))
        L.append(f"| {n} | {agg['ordered_mean'][n]:+.3f} | {agg['unordered_mean'][n]:+.3f}±{agg['unordered_std'][n]:.3f} | {pm:+.3f}±{ps:.3f} |")
    b = agg["bootstrap_frc_minus_gradient_unordered"]
    L.append(f"\n## 池化 bootstrap FRC−梯度（无序）\n均值差 {b['mean']:+.3f}，95% CI [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]，P(差>0)={b['p_gt0']:.3f}\n")
    L.append("## 各种子无序相关与 recovery 方差\n")
    L.append("| seed | FRC无序 | 梯度无序 | FRC偏相关 | recovery std(无序) |")
    L.append("|---|---|---|---|---|")
    for a in all_ana:
        L.append(f"| {a['seed']} | {a['unordered']['frc']:+.3f} | {a['unordered']['gradient_cos']:+.3f} | {a['partial'].get('frc',float('nan')):+.3f} | {a['recovery_std_unordered']:.3f} |")
    fu = agg["unordered_mean"]["frc"]; gu = agg["unordered_mean"]["gradient_cos"]
    fp = agg["partial_mean"].get("frc", float("nan"))
    L.append("\n## 判读\n")
    if fu > gu + 0.1 and b["p_gt0"] > 0.9 and b["ci_low"] > 0:
        L.append(f"- **稳健支持**：跨种子 FRC 无序({fu:+.3f}) > 梯度({gu:+.3f})，bootstrap CI 排除 0，P={b['p_gt0']:.3f}。")
    elif fu > gu and b["p_gt0"] > 0.8:
        L.append(f"- **方向支持但功效仍不足**：FRC({fu:+.3f})>梯度({gu:+.3f})，P={b['p_gt0']:.3f}，CI [{b['ci_low']:+.3f},{b['ci_high']:+.3f}]。")
    else:
        L.append(f"- 扩展后 FRC({fu:+.3f}) vs 梯度({gu:+.3f})，P={b['p_gt0']:.3f}；正面结果未获稳健确认。")
    L.append(f"- FRC 偏相关(控源)均值 {fp:+.3f}；recovery 方差较 5 任务版是否拉开见上表。")
    L.append("\n局限：合成算术；残差固定预算；3 种子；通用校准句。")
    (out / "EXPAND_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"aggregate_unordered": {k: round(v, 3) for k, v in agg["unordered_mean"].items()},
                      "aggregate_partial": {k: round(v, 3) for k, v in agg["partial_mean"].items()},
                      "bootstrap": b, "elapsed_s": agg["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()