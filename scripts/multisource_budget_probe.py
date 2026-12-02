#!/usr/bin/env python3
"""Multi-source budget-constrained sharing probe (decisive experiment).

Tests whether the recoverability SIGNAL has allocation value that overlap
screening + fallback STRUCTURALLY cannot replicate, once the decision problem
is (a) multi-source selection and (b) global budget-constrained joint allocation.

Single-source probes showed recoverability_val == overlap tau0.1 + fallback.
Here each target chooses WHICH source dictionary to share from. Overlap picks
argmax Jaccard; recoverability picks argmax validation recovery. These diverge
when the highest-overlap source fails to span the target delta but a lower-
overlap source does. H1: a target whose overlap-best source is val-infeasible
while its recovery-best source is feasible. H2: under a binding byte budget,
recovery-ordered allocation beats overlap-ordered allocation.

Disjoint train/val/test; ALL decisions on validation recovery only; test only
evaluates. Pre-registered in specs/MULTISOURCE_BUDGET_PROTOCOL.md. GPU1 default.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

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

_spec = importlib.util.spec_from_file_location("ie", ROOT / "scripts/ie_amortization_test.py")
ie = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ie)
mh = ie.mh

from scfc_lora.span_data import SpanExample, SpanEntity

NORM = ROOT / "data_repaired/normalized/fewnerd"

SOURCES = {
    "S1": ["person", "organization", "location", "building"],
    "S2": ["art", "product", "event", "other"],
    "S3": ["person", "organization", "art", "product"],
}
TARGETS = {
    "T1": ["person", "art", "product", "event"],
    "T2": ["organization", "location", "event", "other"],
    "T3": ["person", "organization", "location", "art"],
    "T4": ["building", "art", "product", "other"],
    "T5": ["person", "building", "event", "other"],
    "T6": ["person", "organization", "location", "building"],
}


def jaccard(a, b):
    A, B = set(a), set(b)
    return len(A & B) / len(A | B)


def load_rows():
    tr = [json.loads(l) for l in open(NORM / "train.jsonl") if l.strip()]
    va = [json.loads(l) for l in open(NORM / "val.jsonl") if l.strip()]
    return tr, va


def _mk(r, types, sid):
    ts = set(types)
    ents = [e for e in r.get("entities", []) if e["type"] in ts]
    if not ents:
        return None
    se = tuple(SpanEntity(text=e["text"], type=e["type"], start_token=int(e["start_token"]),
                          end_token=int(e["end_token"])) for e in ents)
    return SpanExample(example_id=str(r.get("id", sid)), tokens=tuple(r["tokens"]),
                       text=r["text"], entities=se, scene_id=sid)


def build_scene(tr, va, types, n_train, n_val, n_test, sid):
    train = []
    for r in tr:
        ex = _mk(r, types, sid)
        if ex is not None:
            train.append(ex)
        if len(train) >= n_train:
            break
    matching = [ex for ex in (_mk(r, types, sid) for r in va) if ex is not None]
    return {"train": train, "val": matching[:n_val], "test": matching[n_val:n_val + n_test],
            "types": sorted(types)}


def best_feasible_rank(per_rank, res_ranks, eps):
    for rr in sorted(res_ranks):
        if per_rank[rr]["recovery_val"] >= 1 - eps:
            return rr
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--solo-rank", type=int, default=8)
    ap.add_argument("--solo-steps", type=int, default=300)
    ap.add_argument("--res-ranks", type=str, default="1,2,4")
    ap.add_argument("--res-steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--seeds", type=str, default="13")
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--tau-grid", type=str, default="0.1,0.2,0.4")
    ap.add_argument("--budget-grid", type=str, default="0.5,0.7,0.9")
    ap.add_argument("--prereg-sha", type=str, default="")
    ap.add_argument("--reuse-from", type=Path, default=None,
                    help="Prior probe JSON; reuse per_seed entries for matching seeds (skip recompute).")
    args = ap.parse_args()
    res_ranks = [int(x) for x in args.res_ranks.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    taus = [float(x) for x in args.tau_grid.split(",")]
    budgets = [float(x) for x in args.budget_grid.split(",")]
    eps = args.epsilon
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tr, va = load_rows()
    composed = mh.build_composed()
    tok = composed.tokenizer
    overlaps = {t: {s: jaccard(tt, st) for s, st in SOURCES.items()} for t, tt in TARGETS.items()}
    print(json.dumps({"event": "design", "sources": SOURCES, "targets": TARGETS,
                      "overlaps": overlaps, "seeds": seeds, "res_ranks": res_ranks,
                      "epsilon": eps, "prereg_sha": args.prereg_sha}), flush=True)

    per_seed = {}
    reuse = {}
    if args.reuse_from and args.reuse_from.exists():
        prior = json.loads(args.reuse_from.read_text())
        reuse = prior.get("per_seed", {})
        print(json.dumps({"event": "reuse", "from": str(args.reuse_from),
                          "available_seeds": list(reuse.keys())}), flush=True)
    for seed in seeds:
        if str(seed) in reuse:
            per_seed[seed] = reuse[str(seed)]
            print(json.dumps({"event": "reuse_seed", "seed": seed}), flush=True)
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        # --- train each source, build per-source dictionary ---
        src_info = {}
        modules = None
        for s, stypes in SOURCES.items():
            sc = build_scene(tr, va, stypes, args.n_train, args.n_val, args.n_test, s)
            feats = ie.make_ie_features(sc["train"], tok, args.max_length)
            mh.train_slot(composed, feats, "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
            d = mh.extract_delta(composed, "solo")
            composed.remove_slot("solo")
            modules = sorted(d.keys())
            D, atoms = ie.build_dictionary({s: d}, [s], args.solo_rank, modules)
            n_atoms = len(atoms[modules[0]])
            dict_bytes = sum(n_atoms * (d[m].shape[0] + d[m].shape[1]) for m in modules) * 2
            coeff_bytes = n_atoms * len(modules) * 4
            src_info[s] = {"D": D, "dict_bytes": dict_bytes, "coeff_bytes": coeff_bytes,
                           "n_atoms": n_atoms, "shape_ref": d}
            print(json.dumps({"event": "source", "seed": seed, "source": s,
                              "dict_bytes": dict_bytes, "n_atoms": n_atoms}), flush=True)
        solo_bytes = ie.lora_bytes(args.solo_rank, modules, src_info["S1"]["shape_ref"], 1)

        # --- targets: solo + per-source per-rank recovery ---
        targets = {}
        for name, ttypes in TARGETS.items():
            sc = build_scene(tr, va, ttypes, args.n_train, args.n_val, args.n_test, name)
            feats = ie.make_ie_features(sc["train"], tok, args.max_length)
            mh.train_slot(composed, feats, "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
            d = mh.extract_delta(composed, "solo")
            composed.remove_slot("solo")
            sv_ef, _ = ie.ie_eval_delta(composed, sc["val"], d, sc["types"])
            st_ef, st_sf = ie.ie_eval_delta(composed, sc["test"], d, sc["types"])
            per_source = {}
            for s in SOURCES:
                D = src_info[s]["D"]
                rec, _ = ie.fit_coefficients(D, d, modules)
                pr = {}
                for rr in res_ranks:
                    ie.install_deltas(composed, "parent", rec)
                    mh.train_slot(composed, feats, "residual", args.res_steps, args.batch, args.lr, rr)
                    res = mh.extract_delta(composed, "residual")
                    composed.remove_slot("residual")
                    composed.remove_slot("parent")
                    combined = {m: rec[m] + res[m] for m in modules}
                    v_ef, _ = ie.ie_eval_delta(composed, sc["val"], combined, sc["types"])
                    t_ef, t_sf = ie.ie_eval_delta(composed, sc["test"], combined, sc["types"])
                    pr[rr] = {"recovery_val": v_ef / sv_ef if sv_ef > 1e-9 else 0.0,
                              "recovery_test": t_ef / st_ef if st_ef > 1e-9 else 0.0,
                              "test_entity_f1": t_ef, "test_span_f1": t_sf,
                              "residual_bytes": ie.lora_bytes(rr, modules, d, 1)}
                    print(json.dumps({"event": "rank", "seed": seed, "scene": name, "source": s,
                                      "overlap": overlaps[name][s], "res_rank": rr,
                                      "recovery_val": pr[rr]["recovery_val"],
                                      "recovery_test": pr[rr]["recovery_test"]}), flush=True)
                per_source[s] = {"overlap": overlaps[name][s], "per_rank": pr,
                                 "best_rank": best_feasible_rank(pr, res_ranks, eps)}
            # source-selection decisions (val-only)
            s_ov = max(SOURCES, key=lambda s: (overlaps[name][s], -list(SOURCES).index(s)))
            ov_rank = per_source[s_ov]["best_rank"]
            ov_dec = ("share", s_ov, ov_rank) if (ov_rank is not None) else ("independent", None, None)
            feasible_sources = [s for s in SOURCES if per_source[s]["best_rank"] is not None]
            if feasible_sources:
                s_rec = max(feasible_sources,
                            key=lambda s: (per_source[s]["per_rank"][per_source[s]["best_rank"]]["recovery_val"],
                                           -per_source[s]["best_rank"]))
                rec_dec = ("share", s_rec, per_source[s_rec]["best_rank"])
            else:
                rec_dec = ("independent", None, None)
            divergence = (ov_dec[0] == "independent" and rec_dec[0] == "share")
            targets[name] = {"solo_test_entity_f1": st_ef, "solo_val_entity_f1": sv_ef,
                             "per_source": per_source, "overlap_best_source": s_ov,
                             "overlap_decision": list(ov_dec), "recovery_decision": list(rec_dec),
                             "h1_divergence": divergence}
            print(json.dumps({"event": "decision", "seed": seed, "scene": name,
                              "overlap_best": s_ov, "overlap_decision": ov_dec,
                              "recovery_decision": rec_dec, "h1_divergence": divergence}), flush=True)
        per_seed[seed] = {"sources": {s: {"dict_bytes": src_info[s]["dict_bytes"],
                                          "coeff_bytes": src_info[s]["coeff_bytes"]} for s in SOURCES},
                          "solo_bytes": solo_bytes, "targets": targets}
        (out / "checkpoint.json").write_text(json.dumps({"per_seed": per_seed}))
        print(json.dumps({"event": "checkpoint", "seed": seed, "seeds_done": list(per_seed)}), flush=True)

    # normalize per_rank keys to int (reused JSON seeds carry string keys)
    for seed in seeds:
        for n, t in per_seed[seed]["targets"].items():
            for s in SOURCES:
                pr = t["per_source"][s]["per_rank"]
                t["per_source"][s]["per_rank"] = {int(k): v for k, v in pr.items()}

    # ---------- strategy evaluation (test only evaluates; decisions val-based) ----------
    def eval_alloc(alloc, seed):
        """alloc: {target: (decision, source, rank)}; bytes amortize opened dictionaries."""
        ps = per_seed[seed]
        opened = set()
        total = 0
        f1s, feas = [], True
        for n, (dec, s, rr) in alloc.items():
            t = ps["targets"][n]
            if dec == "share":
                if s not in opened:
                    total += ps["sources"][s]["dict_bytes"]; opened.add(s)
                total += ps["sources"][s]["coeff_bytes"] + t["per_source"][s]["per_rank"][rr]["residual_bytes"]
                pr = t["per_source"][s]["per_rank"][rr]
                f1s.append(pr["test_entity_f1"])
                if pr["recovery_test"] < 1 - eps:
                    feas = False
            else:
                total += ps["solo_bytes"]
                f1s.append(t["solo_test_entity_f1"])
        indep = len(TARGETS) * ps["solo_bytes"]
        return {"total_bytes": total, "savings_pct": float(100 * (1 - total / indep)),
                "mean_f1": float(np.mean(f1s)), "min_f1": float(np.min(f1s)),
                "epsilon_feasible_test": feas, "opened_sources": sorted(opened),
                "assignment": {n: list(v) for n, v in alloc.items()}}

    def overlap_best_alloc(tau, seed):
        ps = per_seed[seed]; alloc = {}
        for n in TARGETS:
            t = ps["targets"][n]; s = t["overlap_best_source"]
            if t["per_source"][s]["overlap"] >= tau and t["per_source"][s]["best_rank"] is not None:
                alloc[n] = ("share", s, t["per_source"][s]["best_rank"])
            else:
                alloc[n] = ("independent", None, None)
        return alloc

    def recovery_best_alloc(seed):
        ps = per_seed[seed]
        return {n: tuple(ps["targets"][n]["recovery_decision"]) for n in TARGETS}

    def budget_alloc(order_key, seed, B):
        """Greedy: start all-independent; share targets in priority order until bytes<=B.
        order_key ranks targets; source/rank from recovery-best (feasible) choice.
        Both budget strategies share the SAME feasible source choice; only the
        ORDER in which targets are admitted under the budget differs (overlap vs recovery)."""
        ps = per_seed[seed]
        indep = len(TARGETS) * ps["solo_bytes"]
        Bbytes = B * indep
        # candidate share per target = recovery-best feasible source (deployable)
        cand = {}
        for n in TARGETS:
            dec, s, rr = ps["targets"][n]["recovery_decision"]
            if dec == "share":
                cand[n] = (s, rr)
        order = sorted(TARGETS, key=lambda n: order_key(n, seed), reverse=True)
        alloc = {n: ("independent", None, None) for n in TARGETS}
        opened = set(); total = indep
        for n in order:
            if total <= Bbytes:
                break
            if n not in cand:
                continue
            s, rr = cand[n]
            t = ps["targets"][n]
            delta = ps["sources"][s]["coeff_bytes"] + t["per_source"][s]["per_rank"][rr]["residual_bytes"] - ps["solo_bytes"]
            if s not in opened:
                delta += ps["sources"][s]["dict_bytes"]
            alloc[n] = ("share", s, rr)
            total += delta; opened.add(s)
        return alloc

    def ov_order(n, seed):
        return max(per_seed[seed]["targets"][n]["per_source"][s]["overlap"] for s in SOURCES)

    def rec_order(n, seed):
        t = per_seed[seed]["targets"][n]
        dec, s, rr = t["recovery_decision"]
        return t["per_source"][s]["per_rank"][rr]["recovery_val"] if dec == "share" else -1.0

    strat_names = ["all_independent", "recovery_best_source"] + \
                  [f"overlap_best_tau{t}" for t in taus] + \
                  [f"overlap_budget{b}" for b in budgets] + [f"recovery_budget{b}" for b in budgets]
    strategies = {}
    for strat in strat_names:
        per = []
        for seed in seeds:
            if strat == "all_independent":
                alloc = {n: ("independent", None, None) for n in TARGETS}
            elif strat == "recovery_best_source":
                alloc = recovery_best_alloc(seed)
            elif strat.startswith("overlap_best_tau"):
                alloc = overlap_best_alloc(float(strat.replace("overlap_best_tau", "")), seed)
            elif strat.startswith("overlap_budget"):
                alloc = budget_alloc(ov_order, seed, float(strat.replace("overlap_budget", "")))
            else:
                alloc = budget_alloc(rec_order, seed, float(strat.replace("recovery_budget", "")))
            per.append(eval_alloc(alloc, seed))
        strategies[strat] = {"savings_pct_mean": float(np.mean([p["savings_pct"] for p in per])),
                             "mean_f1_mean": float(np.mean([p["mean_f1"] for p in per])),
                             "mean_f1_std": float(np.std([p["mean_f1"] for p in per], ddof=1)) if len(per) > 1 else 0.0,
                             "min_f1_mean": float(np.mean([p["min_f1"] for p in per])),
                             "epsilon_feasible_test_seeds": sum(p["epsilon_feasible_test"] for p in per),
                             "per_seed": per}

    # ---------- H1 divergence summary ----------
    divergence = {}
    for seed in seeds:
        div = [n for n in TARGETS if per_seed[seed]["targets"][n]["h1_divergence"]]
        src_diff = [n for n in TARGETS
                    if per_seed[seed]["targets"][n]["recovery_decision"][0] == "share"
                    and per_seed[seed]["targets"][n]["recovery_decision"][1] != per_seed[seed]["targets"][n]["overlap_best_source"]]
        divergence[seed] = {"h1_targets": div, "source_choice_differs": src_diff}

    result = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "prereg_sha256": args.prereg_sha, "sources": SOURCES, "targets": TARGETS,
              "overlaps": overlaps, "per_seed": per_seed, "strategies_test": strategies,
              "divergence": divergence, "elapsed_seconds": time.perf_counter() - t0}
    (out / "multisource_budget.json").write_text(json.dumps(result, indent=2))

    L = ["# 多源·预算约束共享分配探针\n",
         f"K={len(SOURCES)} 源，M={len(TARGETS)} 目标，{len(seeds)} 种子，ε={eps}，验证驱动决策、测试只评估。耗时 {result['elapsed_seconds']:.0f}s。",
         f"预注册 SHA256：{args.prereg_sha}\n",
         "## H1 选源分离（重叠最优源不可行而恢复最优源可行）\n"]
    for seed in seeds:
        d = divergence[seed]
        L.append(f"- 种子{seed}：H1 分离目标 {d['h1_targets']}；选源不同（含双方可行）{d['source_choice_differs']}")
    L.append("\n## 策略对比（测试集，多种子均值）\n")
    L.append("| 策略 | 省字节% | 平均F1±std | 最低F1 | ε-可行种子 |")
    L.append("|---|---|---|---|---|")
    for strat in strat_names:
        s = strategies[strat]
        L.append(f"| {strat} | {s['savings_pct_mean']:.1f} | {s['mean_f1_mean']:.4f}±{s['mean_f1_std']:.4f} | "
                 f"{s['min_f1_mean']:.4f} | {s['epsilon_feasible_test_seeds']}/{len(seeds)} |")
    L.append("\n## 每目标选源与恢复率（首个种子，秩一 val）\n")
    L.append("| 目标 | J(S1/S2/S3) | 重叠最优源 | 重叠决策 | 恢复决策 | H1 |")
    L.append("|---|---|---|---|---|---|")
    s0 = seeds[0]
    for n in TARGETS:
        t = per_seed[s0]["targets"][n]
        js = "/".join(f"{t['per_source'][s]['overlap']:.2f}" for s in SOURCES)
        L.append(f"| {n} | {js} | {t['overlap_best_source']} | {t['overlap_decision']} | "
                 f"{t['recovery_decision']} | {'是' if t['h1_divergence'] else '否'} |")
    (out / "MULTISOURCE_BUDGET_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"divergence": divergence,
                      "recovery_best_source": {k: strategies["recovery_best_source"][k] for k in
                                               ["savings_pct_mean", "mean_f1_mean", "epsilon_feasible_test_seeds"]},
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()