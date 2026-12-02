#!/usr/bin/env python3
"""Controlled overlap sweep + decision + gating validation (ARIS R4 / R6 / gating).

Addresses the load-bearing gaps surfaced by the ARIS audit chain:
  R4  single-dataset continuous overlap sweep (uniform 4-type granularity,
      controlled Jaccard to a fixed source) -> non-trivial recovery-vs-overlap
      monotonicity test, removing the cross-dataset confound / within-CrossNER reversal.
  R6  intermediate-overlap multi-seed decision: a tau grid that CROSSES the overlap
      values so assignments actually differ; auto vs all-share vs all-independent.
  gating  residual-rank gating (smallest rank meeting recovery >= 1-epsilon) vs
      fixed rank-2: does it spend bytes on accuracy gaps?

Few-NERD generative span extraction; entity-set AND span F1 both recorded.
Physical GPU1 only. Reuses ie_amortization_test helpers.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("ie", ROOT / "scripts/ie_amortization_test.py")
ie = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ie)
mh = ie.mh

from scfc_lora.span_data import SpanExample, SpanEntity

NORM = ROOT / "data_repaired/normalized/fewnerd"
SOURCE = ["person", "organization", "location", "building"]
# 4-type targets (uniform granularity) with Jaccard to SOURCE in {1.0, 0.6, 0.333, 0.143, 0.0}
TARGETS = {
    "ov100": ["person", "organization", "location", "building"],  # 4/4 = 1.0
    "ov60": ["person", "organization", "location", "art"],        # 3/5 = 0.6
    "ov33": ["person", "organization", "art", "product"],         # 2/6 = 0.333
    "ov14": ["person", "art", "product", "event"],                # 1/7 = 0.143
    "ov00": ["art", "product", "event", "other"],                 # 0/8 = 0.0
}
TAU_GRID = [0.1, 0.2, 0.4, 0.5, 0.7]


def jaccard(a, b):
    A, B = set(a), set(b)
    return len(A & B) / len(A | B)


def load_rows():
    tr = [json.loads(l) for l in open(NORM / "train.jsonl") if l.strip()]
    va = [json.loads(l) for l in open(NORM / "val.jsonl") if l.strip()]
    return tr, va


def build_scene(tr, va, types, n_train, n_test, sid):
    ts = set(types)

    def filt(rows, n):
        out = []
        for r in rows:
            ents = [e for e in r.get("entities", []) if e["type"] in ts]
            if not ents:
                continue
            se = tuple(SpanEntity(text=e["text"], type=e["type"], start_token=int(e["start_token"]),
                                  end_token=int(e["end_token"])) for e in ents)
            out.append(SpanExample(example_id=str(r.get("id", len(out))), tokens=tuple(r["tokens"]),
                                   text=r["text"], entities=se, scene_id=sid))
            if len(out) >= n:
                break
        return out

    return {"train": filt(tr, n_train), "test": filt(va, n_test), "types": sorted(types)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--solo-rank", type=int, default=8)
    ap.add_argument("--solo-steps", type=int, default=300)
    ap.add_argument("--res-ranks", type=str, default="1,2,4")
    ap.add_argument("--res-steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--seeds", type=str, default="13,42,123")
    ap.add_argument("--epsilon", type=float, default=0.05)
    args = ap.parse_args()
    res_ranks = [int(x) for x in args.res_ranks.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tr, va = load_rows()
    composed = mh.build_composed()
    tok = composed.tokenizer
    overlaps = {name: jaccard(types, SOURCE) for name, types in TARGETS.items()}
    print(json.dumps({"event": "design", "source": SOURCE, "overlaps": overlaps,
                      "res_ranks": res_ranks, "seeds": seeds, "epsilon": args.epsilon}), flush=True)

    per_seed = {}
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        src = build_scene(tr, va, SOURCE, args.n_train, args.n_test, "source")
        src_feats = ie.make_ie_features(src["train"], tok, args.max_length)
        mh.train_slot(composed, src_feats, "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
        d_src = mh.extract_delta(composed, "solo")
        composed.remove_slot("solo")
        src_ef, src_sf = ie.ie_eval_delta(composed, src["test"], d_src, src["types"])
        modules = sorted(d_src.keys())
        D, atoms = ie.build_dictionary({"source": d_src}, ["source"], args.solo_rank, modules)
        n_atoms = len(atoms[modules[0]])
        dict_bytes = sum(n_atoms * (d_src[m].shape[0] + d_src[m].shape[1]) for m in modules) * 2
        solo_bytes = ie.lora_bytes(args.solo_rank, modules, d_src, 1)
        coeff_bytes = n_atoms * len(modules) * 4
        print(json.dumps({"event": "source", "seed": seed, "entity_f1": src_ef, "span_f1": src_sf,
                          "n_atoms": n_atoms, "dict_bytes": dict_bytes, "solo_bytes": solo_bytes}), flush=True)

        targets = {}
        for name, types in TARGETS.items():
            sc = build_scene(tr, va, types, args.n_train, args.n_test, name)
            feats = ie.make_ie_features(sc["train"], tok, args.max_length)
            mh.train_slot(composed, feats, "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
            d = mh.extract_delta(composed, "solo")
            composed.remove_slot("solo")
            ef, sf = ie.ie_eval_delta(composed, sc["test"], d, sc["types"])
            rec, _ = ie.fit_coefficients(D, d, modules)
            per_rank = {}
            for rr in res_ranks:
                ie.install_deltas(composed, "parent", rec)
                mh.train_slot(composed, feats, "residual", args.res_steps, args.batch, args.lr, rr)
                res = mh.extract_delta(composed, "residual")
                composed.remove_slot("residual")
                composed.remove_slot("parent")
                combined = {m: rec[m] + res[m] for m in modules}
                sef, ssf = ie.ie_eval_delta(composed, sc["test"], combined, sc["types"])
                recovery = sef / ef if ef > 1e-9 else 0.0
                per_rank[rr] = {"entity_f1": sef, "span_f1": ssf, "entity_recovery": recovery,
                                "residual_bytes": ie.lora_bytes(rr, modules, d, 1)}
                print(json.dumps({"event": "share", "seed": seed, "scene": name, "overlap": overlaps[name],
                                  "res_rank": rr, "entity_f1": sef, "span_f1": ssf,
                                  "entity_recovery": recovery}), flush=True)
            gate_rank = next((rr for rr in sorted(res_ranks)
                              if per_rank[rr]["entity_recovery"] >= 1 - args.epsilon), max(res_ranks))
            targets[name] = {"overlap": overlaps[name], "types": types, "solo_entity_f1": ef,
                             "solo_span_f1": sf, "per_rank": per_rank, "gate_rank": gate_rank,
                             "n_train": len(sc["train"]), "n_test": len(sc["test"])}
        per_seed[seed] = {"source_solo_entity_f1": src_ef, "dict_bytes": dict_bytes,
                          "solo_bytes": solo_bytes, "coeff_bytes": coeff_bytes, "targets": targets}

    # ---- R4: recovery vs overlap at fixed rank-2 (and each rank), single dataset ----
    r4 = {}
    for rr in res_ranks:
        pts = [(per_seed[s]["targets"][n]["overlap"], per_seed[s]["targets"][n]["per_rank"][rr]["entity_recovery"])
               for s in seeds for n in TARGETS]
        ov = np.array([p[0] for p in pts])
        rec = np.array([p[1] for p in pts])
        rho, pval = spearmanr(ov, rec)
        by_ov = {}
        for n in TARGETS:
            vals = [per_seed[s]["targets"][n]["per_rank"][rr]["entity_recovery"] for s in seeds]
            by_ov[n] = {"overlap": overlaps[n], "recovery_mean": float(np.mean(vals)),
                        "recovery_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        r4[rr] = {"spearman_rho": float(rho), "spearman_p": float(pval), "n_points": len(pts),
                  "by_overlap": by_ov}

    # ---- R6: decision across tau grid crossing the overlaps, multi-seed ----
    def strategy_bytes_f1(assign, seed, rank):
        ps = per_seed[seed]
        n_share = sum(v == "share" for v in assign.values())
        total = (ps["dict_bytes"] if n_share > 0 else 0)
        f1s = []
        for n, dec in assign.items():
            t = ps["targets"][n]
            if dec == "share":
                total += t["per_rank"][rank]["residual_bytes"] + ps["coeff_bytes"]
                f1s.append(t["per_rank"][rank]["entity_f1"])
            else:
                total += ps["solo_bytes"]
                f1s.append(t["solo_entity_f1"])
        indep_total = len(TARGETS) * ps["solo_bytes"]
        return {"bytes": total, "savings_pct": float(100 * (1 - total / indep_total)),
                "mean_f1": float(np.mean(f1s)), "min_f1": float(np.min(f1s)), "assignment": assign}

    r6 = {}
    strategies = ["all_independent", "all_share"] + [f"auto_tau{t}" for t in TAU_GRID]
    for strat in strategies:
        per = []
        for seed in seeds:
            if strat == "all_independent":
                assign = {n: "independent" for n in TARGETS}
            elif strat == "all_share":
                assign = {n: "share" for n in TARGETS}
            else:
                tau = float(strat.replace("auto_tau", ""))
                assign = {n: ("share" if overlaps[n] >= tau else "independent") for n in TARGETS}
            per.append(strategy_bytes_f1(assign, seed, 2))
        r6[strat] = {"bytes_mean": float(np.mean([p["bytes"] for p in per])),
                     "savings_pct_mean": float(np.mean([p["savings_pct"] for p in per])),
                     "mean_f1_mean": float(np.mean([p["mean_f1"] for p in per])),
                     "mean_f1_std": float(np.std([p["mean_f1"] for p in per], ddof=1)),
                     "min_f1_mean": float(np.mean([p["min_f1"] for p in per])),
                     "per_seed": per}

    # ---- gating vs fixed rank-2 ----
    gating = {}
    for seed in seeds:
        ps = per_seed[seed]
        gate_total = ps["dict_bytes"]
        fixed_total = ps["dict_bytes"]
        gate_f1, fixed_f1, gate_rank_by_ov = [], [], {}
        for n in TARGETS:
            t = ps["targets"][n]
            gr = t["gate_rank"]
            gate_total += t["per_rank"][gr]["residual_bytes"] + ps["coeff_bytes"]
            fixed_total += t["per_rank"][2]["residual_bytes"] + ps["coeff_bytes"]
            gate_f1.append(t["per_rank"][gr]["entity_f1"])
            fixed_f1.append(t["per_rank"][2]["entity_f1"])
            gate_rank_by_ov[n] = {"overlap": t["overlap"], "gate_rank": gr,
                                  "recovery_at_gate": t["per_rank"][gr]["entity_recovery"]}
        gating[seed] = {"gate_bytes": gate_total, "fixed_rank2_bytes": fixed_total,
                        "gate_mean_f1": float(np.mean(gate_f1)), "fixed_rank2_mean_f1": float(np.mean(fixed_f1)),
                        "gate_min_f1": float(np.min(gate_f1)), "fixed_rank2_min_f1": float(np.min(fixed_f1)),
                        "gate_rank_by_overlap": gate_rank_by_ov}

    result = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "source": SOURCE, "overlaps": overlaps, "per_seed": per_seed,
              "R4_recovery_vs_overlap": r4, "R6_decision": r6, "gating": gating,
              "elapsed_seconds": time.perf_counter() - t0}
    (out / "overlap_sweep.json").write_text(json.dumps(result, indent=2))

    # ---- report ----
    L = ["# 控制重叠度扫描 + 决策 + 门控验证（ARIS R4 / R6 / gating）\n",
         f"Few-NERD 单一数据集、统一四类型粒度、对固定源 {SOURCE} 的受控交并比 {overlaps}。"
         f"多种子 {seeds}，残差秩 {res_ranks}，ε={args.epsilon}。生成式 span 抽取，实体集合与跨度指标均记录。"
         f"耗时 {result['elapsed_seconds']:.0f}s。\n",
         "## R4 恢复率—重叠度（单数据集，去混杂）\n",
         "| 残差秩 | Spearman ρ | p | 点数 |", "|---|---|---|---|"]
    for rr in res_ranks:
        L.append(f"| {rr} | {r4[rr]['spearman_rho']:.3f} | {r4[rr]['spearman_p']:.4f} | {r4[rr]['n_points']} |")
    L.append("\n按重叠度（秩二）平均恢复率：\n\n| 场景 | 交并比 | 恢复率均值±std |")
    L.append("|---|---|---|")
    for n in TARGETS:
        b = r4[2]["by_overlap"][n]
        L.append(f"| {n} | {b['overlap']:.3f} | {b['recovery_mean']:.3f}±{b['recovery_std']:.3f} |")
    L.append("\n## R6 决策（τ 网格跨越重叠取值，多种子，秩二）\n")
    L.append("| 策略 | 省字节% | 平均F1±std | 最低F1 |")
    L.append("|---|---|---|---|")
    for strat in strategies:
        r = r6[strat]
        L.append(f"| {strat} | {r['savings_pct_mean']:.1f} | {r['mean_f1_mean']:.4f}±{r['mean_f1_std']:.4f} | {r['min_f1_mean']:.4f} |")
    L.append("\n## 门控 vs 固定秩二（ε=%.2f）\n" % args.epsilon)
    L.append("| 种子 | 门控字节 | 固定秩二字节 | 门控平均F1 | 固定平均F1 | 门控最低F1 | 固定最低F1 |")
    L.append("|---|---|---|---|---|---|---|")
    for seed in seeds:
        g = gating[seed]
        L.append(f"| {seed} | {g['gate_bytes']:,} | {g['fixed_rank2_bytes']:,} | {g['gate_mean_f1']:.4f} | "
                 f"{g['fixed_rank2_mean_f1']:.4f} | {g['gate_min_f1']:.4f} | {g['fixed_rank2_min_f1']:.4f} |")
    L.append("\n门控秩随重叠度（种子十三）：\n\n| 场景 | 交并比 | 门控秩 | 门控处恢复率 |")
    L.append("|---|---|---|---|")
    for n in TARGETS:
        g = gating[seeds[0]]["gate_rank_by_overlap"][n]
        L.append(f"| {n} | {g['overlap']:.3f} | {g['gate_rank']} | {g['recovery_at_gate']:.3f} |")
    (out / "OVERLAP_SWEEP_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"R4_rank2_spearman": r4[2]["spearman_rho"], "R4_rank2_p": r4[2]["spearman_p"],
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()