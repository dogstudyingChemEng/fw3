#!/usr/bin/env python3
"""Reproduce the fair-ablation Table 9 rows from recoverability_decision.json.

Offline, no retraining. Recomputes:
  - recoverability_val / rank-floor-2 / test-oracle
  - overlap fixed-rank2 baselines
  - overlap tau + validation rank ladder + fallback hybrids
All decisions use validation recovery only; test is evaluation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pr_get(per_rank, r):
    return per_rank.get(str(r), per_rank.get(r))


def decide(per_rank, ranks, eps, key="recovery_val", floor=1):
    for r in sorted(ranks):
        if r < floor:
            continue
        if pr_get(per_rank, r)[key] >= 1 - eps:
            return "share", r
    return "independent", None


def eval_strategy(ps, targets, ar, eps):
    n_share = sum(v[0] == "share" for v in ar.values())
    total = ps["dict_bytes"] if n_share > 0 else 0
    f1s, feasible = [], True
    for n, (dec, rr) in ar.items():
        t = targets[n]
        if dec == "share":
            p = pr_get(t["per_rank"], rr)
            total += p["residual_bytes"] + ps["coeff_bytes"]
            f1s.append(p["test_entity_f1"])
            if p["recovery_test"] < 1 - eps:
                feasible = False
        else:
            total += ps["solo_bytes"]
            f1s.append(t["solo_test_entity_f1"])
    indep = len(targets) * ps["solo_bytes"]
    return {"bytes": total, "savings_pct": float(100 * (1 - total / indep)),
            "mean_f1": float(np.mean(f1s)), "min_f1": float(np.min(f1s)),
            "epsilon_feasible_test": feasible,
            "assignment": {n: list(v) for n, v in ar.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--ranks", default="1,2,4")
    ap.add_argument("--tau-grid", default="0.1,0.2,0.4,0.5,0.7")
    args = ap.parse_args()
    ranks = [int(x) for x in args.ranks.split(",")]
    taus = [float(x) for x in args.tau_grid.split(",")]
    d = json.loads(args.input.read_text())
    seeds = list(d["per_seed"])
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)

    names = ["all_independent", "all_share_rank2", "recoverability_val",
             "recoverability_rankfloor2", "recoverability_oracle"] + \
            [f"overlap_tau{t}" for t in taus] + [f"hybrid_tau{t}" for t in taus]
    per_strategy = {n: [] for n in names}
    for s in seeds:
        ps = d["per_seed"][s]; targets = ps["targets"]
        for name in names:
            if name == "all_independent":
                ar = {n: ("independent", None) for n in targets}
            elif name == "all_share_rank2":
                ar = {n: ("share", 2) for n in targets}
            elif name == "recoverability_val":
                ar = {n: decide(targets[n]["per_rank"], ranks, args.epsilon, "recovery_val", 1) for n in targets}
            elif name == "recoverability_rankfloor2":
                ar = {}
                for n in targets:
                    dec, rr = decide(targets[n]["per_rank"], ranks, args.epsilon, "recovery_val", 1)
                    ar[n] = (dec, max(rr, 2)) if dec == "share" else (dec, None)
            elif name == "recoverability_oracle":
                ar = {n: decide(targets[n]["per_rank"], ranks, args.epsilon, "recovery_test", 1) for n in targets}
            elif name.startswith("overlap_tau"):
                tau = float(name.replace("overlap_tau", ""))
                ar = {n: (("share", 2) if targets[n]["overlap"] >= tau else ("independent", None)) for n in targets}
            else:
                tau = float(name.replace("hybrid_tau", ""))
                ar = {}
                for n in targets:
                    if targets[n]["overlap"] >= tau:
                        ar[n] = decide(targets[n]["per_rank"], ranks, args.epsilon, "recovery_val", 1)
                    else:
                        ar[n] = ("independent", None)
            per_strategy[name].append(eval_strategy(ps, targets, ar, args.epsilon))

    agg = {}
    for name, per in per_strategy.items():
        agg[name] = {"savings_pct_mean": float(np.mean([p["savings_pct"] for p in per])),
                     "savings_pct_std": float(np.std([p["savings_pct"] for p in per], ddof=1)) if len(per) > 1 else 0.0,
                     "mean_f1_mean": float(np.mean([p["mean_f1"] for p in per])),
                     "mean_f1_std": float(np.std([p["mean_f1"] for p in per], ddof=1)) if len(per) > 1 else 0.0,
                     "min_f1_mean": float(np.mean([p["min_f1"] for p in per])),
                     "epsilon_feasible_test_seeds": sum(p["epsilon_feasible_test"] for p in per),
                     "per_seed": per}
    result = {"config": {"input": str(args.input), "epsilon": args.epsilon, "ranks": ranks, "taus": taus},
              "note": "All decisions validation-only; test only evaluates. Reproduces Table 9 fair ablation.",
              "strategies": agg}
    (out / "fair_ablation.json").write_text(json.dumps(result, indent=2))
    L = ["# 公平秩自适应消融（Table 9 可复现推导）\n",
         f"输入 {args.input}；ε={args.epsilon}；秩 {ranks}；τ {taus}。决策只读验证恢复率，测试只评估。\n",
         "| 策略 | 省字节%±std | 平均F1±std | 最低F1 | ε-可行种子 |",
         "|---|---|---|---|---|"]
    for name in names:
        a = agg[name]
        L.append(f"| {name} | {a['savings_pct_mean']:.2f}±{a['savings_pct_std']:.2f} | "
                 f"{a['mean_f1_mean']:.4f}±{a['mean_f1_std']:.4f} | {a['min_f1_mean']:.4f} | "
                 f"{a['epsilon_feasible_test_seeds']}/{len(seeds)} |")
    L.append("\n## 等价性检查（recoverability_val vs hybrid_tau0.1）\n")
    for i, s in enumerate(seeds):
        a = per_strategy["recoverability_val"][i]; b = per_strategy["hybrid_tau0.1"][i]
        L.append(f"- seed {s}: assignment_equal={a['assignment']==b['assignment']}, "
                 f"savings {a['savings_pct']:.4f}/{b['savings_pct']:.4f}, "
                 f"F1 {a['mean_f1']:.6f}/{b['mean_f1']:.6f}, feasible {a['epsilon_feasible_test']}/{b['epsilon_feasible_test']}")
    (out / "FAIR_ABLATION_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()