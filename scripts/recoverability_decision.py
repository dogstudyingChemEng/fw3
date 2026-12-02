#!/usr/bin/env python3
"""Recoverability-aware share/isolate decision (validation-driven, deployable).

Elevates the recoverability-aware decision from an offline reconstruction to a
validated METHOD. Key distinction from the overlap heuristic and from the earlier
gating (which selected rank on the test set = oracle):

  * Each scene has DISJOINT train / validation / test splits.
  * Recoverability (shared/solo F1) is measured on VALIDATION for residual ranks
    {1,2,4}. The share/isolate decision and the smallest constraint-satisfying
    rank are chosen using VALIDATION ONLY (target recovery >= 1-epsilon).
  * The decision is then evaluated on TEST (never used for selection).

Compares, on the test set and across seeds:
  - recoverability_val   : validation-driven decision (the proposed method)
  - recoverability_oracle: test-driven decision (upper bound, NOT deployable)
  - overlap tau-grid     : Algorithm 1 (share iff Jaccard >= tau, fixed rank 2)
  - all_share (rank2), all_independent
Reports bytes / savings / mean+min test F1 / per-scene epsilon-feasibility on test,
and the validation->test generalization of the decision.

Few-NERD generative span extraction; entity-set AND span F1 recorded. GPU1 only.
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
TARGETS = {
    "ov100": ["person", "organization", "location", "building"],
    "ov60": ["person", "organization", "location", "art"],
    "ov33": ["person", "organization", "art", "product"],
    "ov14": ["person", "art", "product", "event"],
    "ov00": ["art", "product", "event", "other"],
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
    ts = set(types)
    train = []
    for r in tr:
        ex = _mk(r, types, sid)
        if ex is not None:
            train.append(ex)
        if len(train) >= n_train:
            break
    matching = [ex for ex in (_mk(r, types, sid) for r in va) if ex is not None]
    val = matching[:n_val]
    test = matching[n_val:n_val + n_test]
    return {"train": train, "val": val, "test": test, "types": sorted(types)}


def decide(recovery_by_rank, res_ranks, eps):
    """Smallest rank meeting recovery >= 1-eps; else isolate. Uses given recovery dict."""
    for rr in sorted(res_ranks):
        if recovery_by_rank[rr] >= 1 - eps:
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
    ap.add_argument("--seeds", type=str, default="13,42,123")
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
    print(json.dumps({"event": "design", "overlaps": overlaps, "res_ranks": res_ranks,
                      "seeds": seeds, "epsilon": args.epsilon, "n_val": args.n_val,
                      "n_test": args.n_test}), flush=True)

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
        print(json.dumps({"event": "source", "seed": seed, "dict_bytes": dict_bytes,
                          "solo_bytes": solo_bytes, "n_atoms": n_atoms}), flush=True)

        targets = {}
        for name, types in TARGETS.items():
            sc = build_scene(tr, va, types, args.n_train, args.n_val, args.n_test, name)
            feats = ie.make_ie_features(sc["train"], tok, args.max_length)
            mh.train_slot(composed, feats, "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
            d = mh.extract_delta(composed, "solo")
            composed.remove_slot("solo")
            solo_val_ef, solo_val_sf = ie.ie_eval_delta(composed, sc["val"], d, sc["types"])
            solo_test_ef, solo_test_sf = ie.ie_eval_delta(composed, sc["test"], d, sc["types"])
            rec, _ = ie.fit_coefficients(D, d, modules)
            per_rank = {}
            for rr in res_ranks:
                ie.install_deltas(composed, "parent", rec)
                mh.train_slot(composed, feats, "residual", args.res_steps, args.batch, args.lr, rr)
                res = mh.extract_delta(composed, "residual")
                composed.remove_slot("residual")
                composed.remove_slot("parent")
                combined = {m: rec[m] + res[m] for m in modules}
                val_ef, val_sf = ie.ie_eval_delta(composed, sc["val"], combined, sc["types"])
                test_ef, test_sf = ie.ie_eval_delta(composed, sc["test"], combined, sc["types"])
                rec_val = val_ef / solo_val_ef if solo_val_ef > 1e-9 else 0.0
                rec_test = test_ef / solo_test_ef if solo_test_ef > 1e-9 else 0.0
                per_rank[rr] = {"val_entity_f1": val_ef, "test_entity_f1": test_ef,
                                "val_span_f1": val_sf, "test_span_f1": test_sf,
                                "recovery_val": rec_val, "recovery_test": rec_test,
                                "residual_bytes": ie.lora_bytes(rr, modules, d, 1)}
                print(json.dumps({"event": "rank", "seed": seed, "scene": name, "overlap": overlaps[name],
                                  "res_rank": rr, "recovery_val": rec_val, "recovery_test": rec_test}), flush=True)
            val_dec, val_rank = decide({rr: per_rank[rr]["recovery_val"] for rr in res_ranks}, res_ranks, args.epsilon)
            oracle_dec, oracle_rank = decide({rr: per_rank[rr]["recovery_test"] for rr in res_ranks}, res_ranks, args.epsilon)
            targets[name] = {"overlap": overlaps[name], "types": types,
                             "solo_val_entity_f1": solo_val_ef, "solo_test_entity_f1": solo_test_ef,
                             "solo_val_span_f1": solo_val_sf, "solo_test_span_f1": solo_test_sf,
                             "per_rank": per_rank, "val_decision": val_dec, "val_rank": val_rank,
                             "oracle_decision": oracle_dec, "oracle_rank": oracle_rank,
                             "n_train": len(sc["train"]), "n_val": len(sc["val"]), "n_test": len(sc["test"])}
            print(json.dumps({"event": "decision", "seed": seed, "scene": name,
                              "val_decision": val_dec, "val_rank": val_rank,
                              "oracle_decision": oracle_dec, "oracle_rank": oracle_rank}), flush=True)
        per_seed[seed] = {"dict_bytes": dict_bytes, "solo_bytes": solo_bytes,
                          "coeff_bytes": coeff_bytes, "targets": targets}

    # ---- strategy evaluation on TEST ----
    def eval_strategy(assign_rank, seed):
        # assign_rank: name -> ("share", rank) or ("independent", None)
        ps = per_seed[seed]
        n_share = sum(v[0] == "share" for v in assign_rank.values())
        total = (ps["dict_bytes"] if n_share > 0 else 0)
        f1s, feasible, rec_test = [], True, {}
        for n, (dec, rr) in assign_rank.items():
            t = ps["targets"][n]
            if dec == "share":
                total += t["per_rank"][rr]["residual_bytes"] + ps["coeff_bytes"]
                f1s.append(t["per_rank"][rr]["test_entity_f1"])
                rt = t["per_rank"][rr]["recovery_test"]
                rec_test[n] = rt
                if rt < 1 - args.epsilon:
                    feasible = False
            else:
                total += ps["solo_bytes"]
                f1s.append(t["solo_test_entity_f1"])
                rec_test[n] = 1.0
        indep = len(TARGETS) * ps["solo_bytes"]
        return {"bytes": total, "savings_pct": float(100 * (1 - total / indep)),
                "mean_f1": float(np.mean(f1s)), "min_f1": float(np.min(f1s)),
                "epsilon_feasible_test": feasible, "per_scene_recovery_test": rec_test,
                "assignment": {n: list(v) for n, v in assign_rank.items()}}

    strategies = {}
    strat_names = ["all_independent", "all_share_rank2", "recoverability_val", "recoverability_oracle"] + \
                  [f"overlap_tau{t}" for t in taus]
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
            elif strat == "recoverability_oracle":
                ar = {n: (ps["targets"][n]["oracle_decision"], ps["targets"][n]["oracle_rank"]) for n in TARGETS}
            else:
                tau = float(strat.replace("overlap_tau", ""))
                ar = {n: (("share", 2) if overlaps[n] >= tau else ("independent", None)) for n in TARGETS}
            per.append(eval_strategy(ar, seed))
        strategies[strat] = {
            "bytes_mean": float(np.mean([p["bytes"] for p in per])),
            "savings_pct_mean": float(np.mean([p["savings_pct"] for p in per])),
            "mean_f1_mean": float(np.mean([p["mean_f1"] for p in per])),
            "mean_f1_std": float(np.std([p["mean_f1"] for p in per], ddof=1)),
            "min_f1_mean": float(np.mean([p["min_f1"] for p in per])),
            "epsilon_feasible_test_seeds": sum(p["epsilon_feasible_test"] for p in per),
            "per_seed": per}

    # ---- validation -> test generalization of the recoverability decision ----
    gen = {}
    for seed in seeds:
        ps = per_seed[seed]
        val_feas_test_feas = val_feas_test_viol = 0
        for n in TARGETS:
            t = ps["targets"][n]
            if t["val_decision"] == "share":
                rt = t["per_rank"][t["val_rank"]]["recovery_test"]
                if rt >= 1 - args.epsilon:
                    val_feas_test_feas += 1
                else:
                    val_feas_test_viol += 1
        gen[seed] = {"val_share_scenes": val_feas_test_feas + val_feas_test_viol,
                     "val_share_test_feasible": val_feas_test_feas,
                     "val_share_test_violation": val_feas_test_viol}

    result = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "source": SOURCE, "overlaps": overlaps, "per_seed": per_seed,
              "strategies_test": strategies, "val_to_test_generalization": gen,
              "elapsed_seconds": time.perf_counter() - t0}
    (out / "recoverability_decision.json").write_text(json.dumps(result, indent=2))

    L = ["# 可恢复率感知决策（验证集驱动，可部署）\n",
         f"Few-NERD 五场景（交并比 {overlaps}）， 不相交 train/val/test，三种子 {seeds}，"
         f"残差秩 {res_ranks}，ε={args.epsilon}。决策仅用验证集恢复率（最小达标秩，否则隔离），测试集仅用于评估。"
         f"耗时 {result['elapsed_seconds']:.0f}s。\n",
         "## 策略对比（测试集，多种子均值）\n",
         "| 策略 | 省字节% | 平均F1±std | 最低F1 | ε-可行种子数/3 |",
         "|---|---|---|---|---|"]
    for strat in strat_names:
        s = strategies[strat]
        L.append(f"| {strat} | {s['savings_pct_mean']:.1f} | {s['mean_f1_mean']:.4f}±{s['mean_f1_std']:.4f} | "
                 f"{s['min_f1_mean']:.4f} | {s['epsilon_feasible_test_seeds']}/3 |")
    L.append("\n## 验证集→测试集泛化（可恢复率决策）\n")
    L.append("| 种子 | 验证集判共享场景数 | 测试集仍可行 | 测试集违约 |")
    L.append("|---|---|---|---|")
    for seed in seeds:
        g = gen[seed]
        L.append(f"| {seed} | {g['val_share_scenes']} | {g['val_share_test_feasible']} | {g['val_share_test_violation']} |")
    L.append("\n## 每场景验证/测试恢复率与决策（种子十三）\n")
    L.append("| 场景 | 交并比 | 秩一val/test | 秩二val/test | 秩四val/test | 验证决策 | 测试oracle |")
    L.append("|---|---|---|---|---|---|---|")
    for n in TARGETS:
        t = per_seed[seeds[0]]["targets"][n]
        pr = t["per_rank"]
        L.append(f"| {n} | {t['overlap']:.3f} | {pr[1]['recovery_val']:.3f}/{pr[1]['recovery_test']:.3f} | "
                 f"{pr[2]['recovery_val']:.3f}/{pr[2]['recovery_test']:.3f} | {pr[4]['recovery_val']:.3f}/{pr[4]['recovery_test']:.3f} | "
                 f"{t['val_decision']}@{t['val_rank']} | {t['oracle_decision']}@{t['oracle_rank']} |")
    (out / "RECOVERABILITY_DECISION_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"recoverability_val": {k: strategies["recoverability_val"][k] for k in
                      ["savings_pct_mean", "mean_f1_mean", "min_f1_mean", "epsilon_feasible_test_seeds"]},
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()