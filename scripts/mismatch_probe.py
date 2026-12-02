#!/usr/bin/env python3
"""Bidirectional-mismatch probe: does the recoverability decision SIGNAL have
independent allocation value over overlap screening + validation rank ladder?

The cold review showed that in the original 5-scene pool, tau0.1 overlap + val
rank ladder + fallback is EXACTLY equivalent to recoverability_val (the signal
adds no marginal value). To isolate the signal, this probe expands the pool with
multiple HIGH-overlap scenes that may be UNRECOVERABLE (heterogeneous other/event
types) alongside LOW-overlap RECOVERABLE scenes. If such bidirectional mismatch
exists, any single overlap threshold misallocates in both directions while a
recoverability-aware decision handles both.

Disjoint train/val/test; decision on VALIDATION recovery only (no test oracle);
test for evaluation. Compares recoverability_val vs overlap fixed-rank2 vs
overlap+val-rank-ladder hybrids vs rank-floor-2. GPU1 only.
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
# expanded pool: three J=0.6 scenes (art recoverable; other/event possibly not),
# medium and low overlap scenes incl. low-overlap recoverable ov14.
TARGETS = {
    "ov100": ["person", "organization", "location", "building"],   # 1.0
    "ov60_art": ["person", "organization", "location", "art"],     # 0.6
    "ov60_other": ["person", "organization", "location", "other"], # 0.6 (heterogeneous)
    "ov60_event": ["organization", "location", "building", "event"],  # 0.6
    "ov33": ["person", "organization", "art", "product"],          # 0.333
    "ov33_mix": ["person", "building", "art", "other"],            # 0.333
    "ov14": ["person", "art", "product", "event"],                 # 0.143 (recoverable)
    "ov00": ["art", "product", "event", "other"],                  # 0.0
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


def decide(rec_by_rank, res_ranks, eps):
    for rr in sorted(res_ranks):
        if rec_by_rank[rr] >= 1 - eps:
            return "share", rr
    return "independent", None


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
    ap.add_argument("--seeds", type=str, default="13,42")
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--tau-grid", type=str, default="0.1,0.2,0.4,0.5,0.7")
    args = ap.parse_args()
    res_ranks = [int(x) for x in args.res_ranks.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    taus = [float(x) for x in args.tau_grid.split(",")]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tr, va = load_rows()
    composed = mh.build_composed()
    tok = composed.tokenizer
    overlaps = {n: jaccard(t, SOURCE) for n, t in TARGETS.items()}
    print(json.dumps({"event": "design", "overlaps": overlaps, "seeds": seeds,
                      "res_ranks": res_ranks, "epsilon": args.epsilon}), flush=True)

    per_seed = {}
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        src = build_scene(tr, va, SOURCE, args.n_train, args.n_val, args.n_test, "source")
        src_feats = ie.make_ie_features(src["train"], tok, args.max_length)
        mh.train_slot(composed, src_feats, "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
        d_src = mh.extract_delta(composed, "solo")
        composed.remove_slot("solo")
        modules = sorted(d_src.keys())
        D, atoms = ie.build_dictionary({"source": d_src}, ["source"], args.solo_rank, modules)
        n_atoms = len(atoms[modules[0]])
        dict_bytes = sum(n_atoms * (d_src[m].shape[0] + d_src[m].shape[1]) for m in modules) * 2
        solo_bytes = ie.lora_bytes(args.solo_rank, modules, d_src, 1)
        coeff_bytes = n_atoms * len(modules) * 4
        print(json.dumps({"event": "source", "seed": seed, "dict_bytes": dict_bytes}), flush=True)

        targets = {}
        for name, types in TARGETS.items():
            sc = build_scene(tr, va, types, args.n_train, args.n_val, args.n_test, name)
            feats = ie.make_ie_features(sc["train"], tok, args.max_length)
            mh.train_slot(composed, feats, "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
            d = mh.extract_delta(composed, "solo")
            composed.remove_slot("solo")
            sv_ef, sv_sf = ie.ie_eval_delta(composed, sc["val"], d, sc["types"])
            st_ef, st_sf = ie.ie_eval_delta(composed, sc["test"], d, sc["types"])
            rec, _ = ie.fit_coefficients(D, d, modules)
            per_rank = {}
            for rr in res_ranks:
                ie.install_deltas(composed, "parent", rec)
                mh.train_slot(composed, feats, "residual", args.res_steps, args.batch, args.lr, rr)
                res = mh.extract_delta(composed, "residual")
                composed.remove_slot("residual")
                composed.remove_slot("parent")
                combined = {m: rec[m] + res[m] for m in modules}
                v_ef, v_sf = ie.ie_eval_delta(composed, sc["val"], combined, sc["types"])
                t_ef, t_sf = ie.ie_eval_delta(composed, sc["test"], combined, sc["types"])
                per_rank[rr] = {"recovery_val": v_ef / sv_ef if sv_ef > 1e-9 else 0.0,
                                "recovery_test": t_ef / st_ef if st_ef > 1e-9 else 0.0,
                                "test_entity_f1": t_ef, "test_span_f1": t_sf,
                                "residual_bytes": ie.lora_bytes(rr, modules, d, 1)}
                print(json.dumps({"event": "rank", "seed": seed, "scene": name, "overlap": overlaps[name],
                                  "res_rank": rr, "recovery_val": per_rank[rr]["recovery_val"],
                                  "recovery_test": per_rank[rr]["recovery_test"]}), flush=True)
            vd, vr = decide({rr: per_rank[rr]["recovery_val"] for rr in res_ranks}, res_ranks, args.epsilon)
            targets[name] = {"overlap": overlaps[name], "solo_test_entity_f1": st_ef,
                             "solo_val_entity_f1": sv_ef, "per_rank": per_rank,
                             "val_decision": vd, "val_rank": vr}
            print(json.dumps({"event": "decision", "seed": seed, "scene": name, "overlap": overlaps[name],
                              "val_decision": vd, "val_rank": vr}), flush=True)
        per_seed[seed] = {"dict_bytes": dict_bytes, "solo_bytes": solo_bytes,
                          "coeff_bytes": coeff_bytes, "targets": targets}

    def eval_strategy(ar, seed):
        ps = per_seed[seed]
        n_share = sum(v[0] == "share" for v in ar.values())
        total = (ps["dict_bytes"] if n_share > 0 else 0)
        f1s, feas = [], True
        for n, (dec, rr) in ar.items():
            t = ps["targets"][n]
            if dec == "share":
                total += t["per_rank"][rr]["residual_bytes"] + ps["coeff_bytes"]
                f1s.append(t["per_rank"][rr]["test_entity_f1"])
                if t["per_rank"][rr]["recovery_test"] < 1 - args.epsilon:
                    feas = False
            else:
                total += ps["solo_bytes"]
                f1s.append(t["solo_test_entity_f1"])
        indep = len(TARGETS) * ps["solo_bytes"]
        return {"savings_pct": float(100 * (1 - total / indep)), "mean_f1": float(np.mean(f1s)),
                "min_f1": float(np.min(f1s)), "epsilon_feasible_test": feas,
                "assignment": {n: list(v) for n, v in ar.items()}}

    def hybrid_ar(tau, seed):
        ps = per_seed[seed]
        ar = {}
        for n in TARGETS:
            if overlaps[n] >= tau:
                pr = ps["targets"][n]["per_rank"]
                rk = next((r for r in sorted(res_ranks) if pr[r]["recovery_val"] >= 1 - args.epsilon), None)
                ar[n] = ("share", rk) if rk else ("independent", None)
            else:
                ar[n] = ("independent", None)
        return ar

    strat_names = ["all_independent", "all_share_rank2", "recoverability_val", "recoverability_rankfloor2"] + \
                  [f"overlap_tau{t}" for t in taus] + [f"hybrid_tau{t}" for t in taus]
    strategies = {}
    for strat in strat_names:
        per = []
        for seed in seeds:
            ps = per_seed[seed]
            if strat == "all_independent":
                ar = {n: ("independent", None) for n in TARGETS}
            elif strat == "all_share_rank2":
                ar = {n: ("share", 2) for n in TARGETS}
            elif strat == "recoverability_val":
                ar = {n: (ps["targets"][n]["val_decision"], ps["targets"][n]["val_rank"]) for n in TARGETS}
            elif strat == "recoverability_rankfloor2":
                ar = {n: (ps["targets"][n]["val_decision"],
                          max(ps["targets"][n]["val_rank"], 2) if ps["targets"][n]["val_decision"] == "share" else None)
                      for n in TARGETS}
            elif strat.startswith("overlap_tau"):
                tau = float(strat.replace("overlap_tau", ""))
                ar = {n: (("share", 2) if overlaps[n] >= tau else ("independent", None)) for n in TARGETS}
            else:
                tau = float(strat.replace("hybrid_tau", ""))
                ar = hybrid_ar(tau, seed)
            per.append(eval_strategy(ar, seed))
        strategies[strat] = {"savings_pct_mean": float(np.mean([p["savings_pct"] for p in per])),
                             "mean_f1_mean": float(np.mean([p["mean_f1"] for p in per])),
                             "mean_f1_std": float(np.std([p["mean_f1"] for p in per], ddof=1)) if len(per) > 1 else 0.0,
                             "min_f1_mean": float(np.mean([p["min_f1"] for p in per])),
                             "epsilon_feasible_test_seeds": sum(p["epsilon_feasible_test"] for p in per),
                             "per_seed": per}

    # mismatch analysis: high-overlap-unrecoverable & low-overlap-recoverable (val-based)
    mismatch = {}
    for seed in seeds:
        hi_unrec, lo_rec = [], []
        for n in TARGETS:
            t = per_seed[seed]["targets"][n]
            recoverable = t["val_decision"] == "share"
            if overlaps[n] >= 0.4 and not recoverable:
                hi_unrec.append(n)
            if overlaps[n] < 0.4 and recoverable:
                lo_rec.append(n)
        mismatch[seed] = {"high_overlap_unrecoverable": hi_unrec, "low_overlap_recoverable": lo_rec}

    result = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "source": SOURCE, "overlaps": overlaps, "per_seed": per_seed,
              "strategies_test": strategies, "mismatch": mismatch,
              "elapsed_seconds": time.perf_counter() - t0}
    (out / "mismatch_probe.json").write_text(json.dumps(result, indent=2))

    L = ["# 双向错配探针：可恢复率信号的独立分配价值\n",
         f"扩展场景池（交并比 {overlaps}），{len(seeds)} 种子，验证集驱动决策，测试集评估。耗时 {result['elapsed_seconds']:.0f}s。\n",
         "## 双向错配场景（验证集口径）\n"]
    for seed in seeds:
        m = mismatch[seed]
        L.append(f"- 种子{seed}：高重叠不可恢复 {m['high_overlap_unrecoverable']}；低重叠可恢复 {m['low_overlap_recoverable']}")
    L.append("\n## 策略对比（测试集，多种子均值）\n")
    L.append("| 策略 | 省字节% | 平均F1±std | 最低F1 | ε-可行种子 |")
    L.append("|---|---|---|---|---|")
    for strat in strat_names:
        s = strategies[strat]
        L.append(f"| {strat} | {s['savings_pct_mean']:.1f} | {s['mean_f1_mean']:.4f}±{s['mean_f1_std']:.4f} | "
                 f"{s['min_f1_mean']:.4f} | {s['epsilon_feasible_test_seeds']}/{len(seeds)} |")
    L.append("\n## 每场景验证决策与重叠度（种子十三）\n")
    L.append("| 场景 | 交并比 | 秩一val/test | 秩二val/test | 秩四val/test | 验证决策 |")
    L.append("|---|---|---|---|---|---|")
    for n in TARGETS:
        t = per_seed[seeds[0]]["targets"][n]
        pr = t["per_rank"]
        L.append(f"| {n} | {t['overlap']:.3f} | {pr[1]['recovery_val']:.3f}/{pr[1]['recovery_test']:.3f} | "
                 f"{pr[2]['recovery_val']:.3f}/{pr[2]['recovery_test']:.3f} | {pr[4]['recovery_val']:.3f}/{pr[4]['recovery_test']:.3f} | "
                 f"{t['val_decision']}@{t['val_rank']} |")
    (out / "MISMATCH_PROBE_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"mismatch": mismatch,
                      "recoverability_val": {k: strategies["recoverability_val"][k] for k in
                                             ["savings_pct_mean", "mean_f1_mean", "epsilon_feasible_test_seeds"]},
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()