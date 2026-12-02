#!/usr/bin/env python3
"""Corrected multi-source budget comparison (fixes H2 confound + budget overshoot).

Offline on existing phase-1 per-source recovery data. For each policy:
  overlap_budget : overlap-best source + validation rank ladder/fallback
  recovery_budget: recovery-best feasible source + validation rank ladder/fallback
Targets admitted by policy priority; a share is accepted ONLY if resulting total
bytes <= B * all_independent_bytes. Test set only evaluates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pr_get(per_rank, r):
    return per_rank.get(str(r), per_rank.get(r))


def choose_rank(per_rank, ranks, eps):
    for r in sorted(ranks):
        if pr_get(per_rank, r)["recovery_val"] >= 1 - eps:
            return r
    return None


def candidate(t, sources, ranks, eps, policy):
    best = None
    for s in sources:
        ps = t["per_source"][s]
        r = choose_rank(ps["per_rank"], ranks, eps)
        if r is None:
            continue
        overlap = ps["overlap"]
        rv = pr_get(ps["per_rank"], r)["recovery_val"]
        key = overlap if policy == "overlap" else rv
        if best is None or key > best[0]:
            best = (key, s, r)
    return (best[1], best[2]) if best else None


def eval_alloc(ps, targets, alloc, eps):
    opened = set(); total = 0; f1s = []; feasible = True
    for n, (dec, s, r) in alloc.items():
        t = targets[n]
        if dec == "share":
            if s not in opened:
                total += ps["sources"][s]["dict_bytes"]; opened.add(s)
            p = pr_get(t["per_source"][s]["per_rank"], r)
            total += ps["sources"][s]["coeff_bytes"] + p["residual_bytes"]
            f1s.append(p["test_entity_f1"])
            if p["recovery_test"] < 1 - eps:
                feasible = False
        else:
            total += ps["solo_bytes"]; f1s.append(t["solo_test_entity_f1"])
    indep = len(targets) * ps["solo_bytes"]
    return {"total_bytes": total, "budget_ratio": total / indep,
            "savings_pct": float(100 * (1 - total / indep)),
            "mean_f1": float(np.mean(f1s)), "min_f1": float(np.min(f1s)),
            "epsilon_feasible_test": feasible, "opened_sources": sorted(opened),
            "assignment": {n: list(v) for n, v in alloc.items()}}


def budget_alloc(ps, targets, sources, ranks, eps, B, policy):
    indep = len(targets) * ps["solo_bytes"]; cap = B * indep
    cand = {n: candidate(targets[n], sources, ranks, eps, policy) for n in targets}
    if policy == "overlap":
        priority = {n: max(targets[n]["per_source"][s]["overlap"] for s in sources) for n in targets}
    else:
        priority = {}
        for n in targets:
            c = cand[n]
            if c is None:
                priority[n] = -1.0
            else:
                s, r = c; p = pr_get(targets[n]["per_source"][s]["per_rank"], r)
                priority[n] = (ps["solo_bytes"] - p["residual_bytes"] - ps["sources"][s]["coeff_bytes"]) / ps["solo_bytes"]
    order = sorted(targets, key=lambda n: priority[n], reverse=True)
    alloc = {n: ("independent", None, None) for n in targets}
    opened = set(); total = indep
    for n in order:
        c = cand[n]
        if c is None:
            continue
        s, r = c
        delta = pr_get(targets[n]["per_source"][s]["per_rank"], r)["residual_bytes"] + ps["sources"][s]["coeff_bytes"] - ps["solo_bytes"]
        if s not in opened:
            delta += ps["sources"][s]["dict_bytes"]
        if total + delta <= cap + 1e-6:
            alloc[n] = ("share", s, r); total += delta; opened.add(s)
    return alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--ranks", default="1,2,4")
    ap.add_argument("--budgets", default="0.5,0.7,0.9")
    args = ap.parse_args()
    ranks = [int(x) for x in args.ranks.split(",")]
    budgets = [float(x) for x in args.budgets.split(",")]
    d = json.loads(args.input.read_text()); seeds = list(d["per_seed"]); sources = list(d["sources"])
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    result = {"config": {"input": str(args.input), "epsilon": args.epsilon, "ranks": ranks, "budgets": budgets},
              "note": "Corrected H2: policy-specific source choices; strict budget cap enforced; test only evaluates.",
              "strategies": {}}
    L = ["# 修正版多源预算对照（严格预算，策略特定选源）\n",
         f"ε={args.epsilon}，秩 {ranks}，预算 {budgets}。overlap_budget 用重叠最优源，recovery_budget 用恢复最优源；"
         "仅当加入后总字节≤预算才接入。测试集只评估。\n",
         "| 策略 | 省字节% | 平均F1 | 最低F1 | ε-可行种子 | 预算合规种子 |",
         "|---|---|---|---|---|---|"]
    for policy in ["overlap", "recovery"]:
        for B in budgets:
            name = f"{policy}_budget{B}"
            per = []
            for s in seeds:
                ps = d["per_seed"][s]
                ar = budget_alloc(ps, ps["targets"], sources, ranks, args.epsilon, B, policy)
                per.append(eval_alloc(ps, ps["targets"], ar, args.epsilon))
            agg = {"savings_pct_mean": float(np.mean([p["savings_pct"] for p in per])),
                   "mean_f1_mean": float(np.mean([p["mean_f1"] for p in per])),
                   "mean_f1_std": float(np.std([p["mean_f1"] for p in per], ddof=1)) if len(per) > 1 else 0.0,
                   "min_f1_mean": float(np.mean([p["min_f1"] for p in per])),
                   "epsilon_feasible_test_seeds": sum(p["epsilon_feasible_test"] for p in per),
                   "budget_compliant_seeds": sum(p["budget_ratio"] <= B + 1e-6 for p in per),
                   "per_seed": per}
            result["strategies"][name] = agg
            L.append(f"| {name} | {agg['savings_pct_mean']:.2f} | {agg['mean_f1_mean']:.4f} | "
                     f"{agg['min_f1_mean']:.4f} | {agg['epsilon_feasible_test_seeds']}/{len(seeds)} | "
                     f"{agg['budget_compliant_seeds']}/{len(seeds)} |")
    (out / "budget_comparison_fixed.json").write_text(json.dumps(result, indent=2))
    (out / "BUDGET_COMPARISON_FIXED_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()