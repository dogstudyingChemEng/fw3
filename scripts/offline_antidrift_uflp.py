#!/usr/bin/env python3
"""Offline Anti-Drift feasibility calibration + UFLP consolidation (Algorithm 3).

NO GPU / NO retraining. Re-evaluates decisions on EXISTING result files under
anti-drift gating rules, and formalizes multi-source consolidation as an
uncapacitated facility location problem (UFLP) with a greedy approximation.

Anti-Drift rules (advisor guidance):
  Rule A: residual rank floor r_res >= floor, plus a validation safety margin
          delta: require recovery_val(r) >= 1 - eps + delta. delta is a PRIOR
          set from the validation split-noise scale (sigma ~ 0.039 at n_val=150,
          so delta ~ 0.5-1 sigma = 0.02-0.03), NOT tuned on the test set.
  Rule B: absolute accuracy-drop constraint to suppress small-denominator false
          positives: f_ind,val - f_shared,val <= eps_abs (e.g. 0.03).

UFLP (Algorithm 3): each source dictionary S_j is a facility with fixed opening
cost B (= one independent adapter). Each target i assigned to source j incurs
connection cost rho*_ij * B (min feasible residual). Opening S_j yields positive
net savings iff sum_{i in C_j} (1 - rho*_ij) > 1 (break-even). Greedy: open the
source with largest marginal net savings over unassigned feasible clients,
assign them, repeat until no source gives positive net savings; rest independent.

Test set is ONLY used to report feasibility/F1 of the resulting allocation;
all decisions use validation quantities.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pr_get(per_rank, r):
    return per_rank.get(str(r), per_rank.get(r))


def choose_rank(per_rank, ranks, eps, delta, floor, eps_abs, solo_val, use_abs):
    """Min feasible rank under a rule, or None (independent). Validation-only."""
    cands = []
    for r in sorted(ranks):
        if r < floor:
            continue
        pr = pr_get(per_rank, r)
        if pr is None:
            continue
        if pr["recovery_val"] < 1 - eps + delta:
            continue
        if use_abs:
            val_f1 = pr.get("val_entity_f1")
            if val_f1 is None:
                val_f1 = pr["recovery_val"] * solo_val
            if solo_val - val_f1 > eps_abs:
                continue
        cands.append(r)
    return min(cands) if cands else None


def feas_test(per_rank, r, eps):
    return pr_get(per_rank, r)["recovery_test"] >= 1 - eps


def single_eval(ps, targets, ranks, eps, rule):
    delta, floor, eps_abs, use_abs = rule
    opened = False
    total = 0
    f1s, feas = [], True
    alloc = {}
    for n, t in targets.items():
        solo_val = t["solo_val_entity_f1"]
        r = choose_rank(t["per_rank"], ranks, eps, delta, floor, eps_abs, solo_val, use_abs)
        if r is not None:
            opened = True
            total += ps["coeff_bytes"] + pr_get(t["per_rank"], r)["residual_bytes"]
            f1s.append(pr_get(t["per_rank"], r)["test_entity_f1"])
            if not feas_test(t["per_rank"], r, eps):
                feas = False
            alloc[n] = ["share", r]
        else:
            total += ps["solo_bytes"]
            f1s.append(t["solo_test_entity_f1"])
            alloc[n] = ["independent", None]
    if opened:
        total += ps["dict_bytes"]
    indep = len(targets) * ps["solo_bytes"]
    return {"savings_pct": 100 * (1 - total / indep), "mean_f1": float(np.mean(f1s)),
            "min_f1": float(np.min(f1s)), "epsilon_feasible_test": feas, "assignment": alloc}


def multi_best_source(t, sources, ranks, eps, rule):
    """Recovery-best feasible source under rule; returns (source, rank) or None."""
    delta, floor, eps_abs, use_abs = rule
    solo_val = t["solo_val_entity_f1"]
    best = None
    for s in sources:
        pr = t["per_source"][s]["per_rank"]
        r = choose_rank(pr, ranks, eps, delta, floor, eps_abs, solo_val, use_abs)
        if r is None:
            continue
        rv = pr_get(pr, r)["recovery_val"]
        key = (rv, -r)
        if best is None or key > best[0]:
            best = (key, s, r)
    return (best[1], best[2]) if best else None


def multi_eval(ps, targets, sources, ranks, eps, rule):
    opened = set()
    total = 0
    f1s, feas = [], True
    alloc = {}
    for n, t in targets.items():
        sel = multi_best_source(t, sources, ranks, eps, rule)
        if sel is not None:
            s, r = sel
            opened.add(s)
            total += ps["sources"][s]["coeff_bytes"] + pr_get(t["per_source"][s]["per_rank"], r)["residual_bytes"]
            pr = pr_get(t["per_source"][s]["per_rank"], r)
            f1s.append(pr["test_entity_f1"])
            if pr["recovery_test"] < 1 - eps:
                feas = False
            alloc[n] = ["share", s, r]
        else:
            total += ps["solo_bytes"]
            f1s.append(t["solo_test_entity_f1"])
            alloc[n] = ["independent", None, None]
    for s in opened:
        total += ps["sources"][s]["dict_bytes"]
    indep = len(targets) * ps["solo_bytes"]
    return {"savings_pct": 100 * (1 - total / indep), "mean_f1": float(np.mean(f1s)),
            "min_f1": float(np.min(f1s)), "epsilon_feasible_test": feas,
            "opened_sources": sorted(opened), "assignment": alloc}


def uflp_greedy(ps, targets, sources, ranks, eps, rule):
    """Algorithm 3: greedy facility location with break-even sum(1-rho*)>1."""
    delta, floor, eps_abs, use_abs = rule
    B = ps["solo_bytes"]
    # feasible (target, source) -> min rank and rho*
    conn = {}
    for n, t in targets.items():
        solo_val = t["solo_val_entity_f1"]
        for s in sources:
            r = choose_rank(t["per_source"][s]["per_rank"], ranks, eps, delta, floor, eps_abs, solo_val, use_abs)
            if r is not None:
                resid = pr_get(t["per_source"][s]["per_rank"], r)["residual_bytes"]
                conn[(n, s)] = (r, resid / B)
    unassigned = set(targets)
    opened = {}
    alloc = {n: ["independent", None, None] for n in targets}
    trace = []
    while True:
        best = None
        for s in sources:
            if s in opened:
                continue
            clients = [n for n in unassigned if (n, s) in conn]
            if not clients:
                continue
            # marginal net savings in B units: sum(1 - rho* - coeff/B) - 1
            coeff_ratio = ps["sources"][s]["coeff_bytes"] / B
            net = sum(1 - conn[(n, s)][1] - coeff_ratio for n in clients) - 1
            if best is None or net > best[0]:
                best = (net, s, clients)
        if best is None or best[0] <= 0:
            break
        net, s, clients = best
        opened[s] = clients
        trace.append({"source": s, "marginal_net_savings_B": net,
                      "break_even_sum_1_minus_rho": sum(1 - conn[(n, s)][1] for n in clients),
                      "clients": clients})
        for n in clients:
            r, rho = conn[(n, s)]
            alloc[n] = ["share", s, r]
            unassigned.discard(n)
    # bytes + feasibility
    total = 0
    f1s, feas = [], True
    for s, clients in opened.items():
        total += ps["sources"][s]["dict_bytes"]
        for n in clients:
            r = alloc[n][2]
            pr = pr_get(targets[n]["per_source"][s]["per_rank"], r)
            total += ps["sources"][s]["coeff_bytes"] + pr["residual_bytes"]
            f1s.append(pr["test_entity_f1"])
            if pr["recovery_test"] < 1 - eps:
                feas = False
    for n in unassigned:
        total += ps["solo_bytes"]
        f1s.append(targets[n]["solo_test_entity_f1"])
    indep = len(targets) * B
    return {"savings_pct": 100 * (1 - total / indep), "mean_f1": float(np.mean(f1s)),
            "min_f1": float(np.min(f1s)), "epsilon_feasible_test": feas,
            "opened_sources": sorted(opened), "assignment": alloc, "greedy_trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", type=Path, default=None)
    ap.add_argument("--multi", type=Path, default=None)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--delta-grid", type=str, default="0.0,0.02,0.03")
    ap.add_argument("--eps-abs", type=float, default=0.03)
    ap.add_argument("--rank-floor", type=int, default=2)
    ap.add_argument("--res-ranks", type=str, default="1,2,4")
    args = ap.parse_args()
    ranks = [int(x) for x in args.res_ranks.split(",")]
    deltas = [float(x) for x in args.delta_grid.split(",")]
    eps = args.epsilon
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)

    # rule presets: (delta, floor, eps_abs, use_abs)
    rules = {"baseline_minvalrank": (0.0, 1, 0.0, False)}
    for d in deltas:
        if d > 0:
            rules[f"A_margin{d}"] = (d, 1, 0.0, False)
            rules[f"A_floor{args.rank_floor}_margin{d}"] = (d, args.rank_floor, 0.0, False)
    rules[f"B_abs{args.eps_abs}"] = (0.0, 1, args.eps_abs, True)
    rules[f"A_floor{args.rank_floor}_margin0.02+B_abs{args.eps_abs}"] = (0.02, args.rank_floor, args.eps_abs, True)
    rules[f"A_floor{args.rank_floor}_margin0.03+B_abs{args.eps_abs}"] = (0.03, args.rank_floor, args.eps_abs, True)

    result = {"config": vars(args), "rules": {k: list(v) for k, v in rules.items()},
              "note": "delta is a validation-noise prior (sigma~0.039 at n_val=150), NOT test-tuned; test only evaluates."}
    L = ["# 离线 Anti-Drift 可行性校准＋UFLP 集中选源（算法三）\n",
         f"ε={eps}，秩下限={args.rank_floor}，绝对精度差 ε_abs={args.eps_abs}，δ 网格={deltas}（验证噪声先验，非测试调参）。纯离线、无重训。\n"]

    if args.single and args.single.exists():
        d = json.loads(args.single.read_text())
        seeds = list(d["per_seed"])
        single_res = {}
        L.append("\n## 单源（recoverability_decision）各规则测试 ε-可行性与节省\n")
        L.append("| 规则 | 省字节%均值 | 平均F1 | ε-可行种子 |")
        L.append("|---|---|---|---|")
        for name, rule in rules.items():
            per = [single_eval(d["per_seed"][s], d["per_seed"][s]["targets"], ranks, eps, rule) for s in seeds]
            single_res[name] = {"per_seed": per,
                                "savings_pct_mean": float(np.mean([p["savings_pct"] for p in per])),
                                "mean_f1_mean": float(np.mean([p["mean_f1"] for p in per])),
                                "epsilon_feasible_test_seeds": sum(p["epsilon_feasible_test"] for p in per)}
            r = single_res[name]
            L.append(f"| {name} | {r['savings_pct_mean']:.1f} | {r['mean_f1_mean']:.4f} | {r['epsilon_feasible_test_seeds']}/{len(seeds)} |")
        result["single"] = single_res

    if args.multi and args.multi.exists():
        d = json.loads(args.multi.read_text())
        seeds = list(d["per_seed"])
        sources = list(d["sources"])
        multi_res, uflp_res = {}, {}
        L.append("\n## 多源 恢复率选源 各规则测试 ε-可行性与节省\n")
        L.append("| 规则 | 省字节%均值 | 平均F1 | ε-可行种子 |")
        L.append("|---|---|---|---|")
        for name, rule in rules.items():
            per = [multi_eval(d["per_seed"][s], d["per_seed"][s]["targets"], sources, ranks, eps, rule) for s in seeds]
            multi_res[name] = {"per_seed": per,
                               "savings_pct_mean": float(np.mean([p["savings_pct"] for p in per])),
                               "mean_f1_mean": float(np.mean([p["mean_f1"] for p in per])),
                               "epsilon_feasible_test_seeds": sum(p["epsilon_feasible_test"] for p in per)}
            r = multi_res[name]
            L.append(f"| {name} | {r['savings_pct_mean']:.1f} | {r['mean_f1_mean']:.4f} | {r['epsilon_feasible_test_seeds']}/{len(seeds)} |")
        L.append("\n## 多源 UFLP 贪心集中选源（算法三）各规则\n")
        L.append("| 规则 | 省字节%均值 | 平均F1 | ε-可行种子 | 开启字典(首种子) |")
        L.append("|---|---|---|---|---|")
        for name, rule in rules.items():
            per = [uflp_greedy(d["per_seed"][s], d["per_seed"][s]["targets"], sources, ranks, eps, rule) for s in seeds]
            uflp_res[name] = {"per_seed": per,
                              "savings_pct_mean": float(np.mean([p["savings_pct"] for p in per])),
                              "mean_f1_mean": float(np.mean([p["mean_f1"] for p in per])),
                              "epsilon_feasible_test_seeds": sum(p["epsilon_feasible_test"] for p in per)}
            r = uflp_res[name]
            L.append(f"| {name} | {r['savings_pct_mean']:.1f} | {r['mean_f1_mean']:.4f} | {r['epsilon_feasible_test_seeds']}/{len(seeds)} | {per[0]['opened_sources']} |")
        # break-even illustration
        L.append("\n## 字典开店盈亏平衡（Σ(1−ρ*)>1）\n")
        L.append("开启一份源字典固定消耗 B（=1 个独立适配器）；每个可行目标接入残差消耗 ρ*·B。")
        L.append("净省字节充要条件 Σ_{i∈C_j}(1−ρ*_ij)>1。秩二 ρ*=0.25 时 1−ρ*=0.75，需≥2 个可行目标集中挂载（2×0.75=1.5>1）才净省。")
        result["multi_best_source"] = multi_res
        result["multi_uflp"] = uflp_res

    (out / "antidrift_uflp.json").write_text(json.dumps(result, indent=2, default=str))
    (out / "ANTIDRIFT_UFLP_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()