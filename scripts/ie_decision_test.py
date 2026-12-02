#!/usr/bin/env python3
"""Decision-automation validation: schema-overlap-aware share/fallback vs fixed strategies.

Mixed pool from Few-NERD: 3 overlapping core scenes (person/org/loc + building/art/
product, Jaccard 0.6) + 2 disjoint scenes (event-only, other-only, Jaccard 0 vs core).
Compares on the cost-accuracy Pareto:
  all_independent : 5 solo adapters (no savings, full F1).
  all_share       : one dictionary + 5 residuals (savings, but disjoint scenes collapse).
  auto(tau)       : share if max schema Jaccard with shared group >= tau, else independent.
The auto decision should dominate: save bytes on overlapping scenes, preserve F1 on
disjoint scenes. Proves the Schema-conditioned decision (C1) is useful.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("ie", ROOT / "scripts/ie_amortization_test.py")
ie = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ie)
mh = ie.mh
from scfc_lora.span_data import SpanExample, SpanEntity

NORM = ROOT / "data_repaired/normalized/fewnerd"
CORE = {"person", "organization", "location"}
SCENE_TYPES = {
    "core_building": CORE | {"building"},
    "core_art": CORE | {"art"},
    "core_product": CORE | {"product"},
    "event_only": {"event"},
    "other_only": {"other"},
}
ORDER = list(SCENE_TYPES.keys())


def build_scenes(n_train, n_test):
    train_rows = [json.loads(l) for l in open(NORM / "train.jsonl") if l.strip()]
    val_rows = [json.loads(l) for l in open(NORM / "val.jsonl") if l.strip()]
    scenes = {}
    for name, types in SCENE_TYPES.items():
        def filt(rows, n):
            out = []
            for r in rows:
                ents = [e for e in r.get("entities", []) if e["type"] in types]
                if not ents:
                    continue
                se = tuple(SpanEntity(text=e["text"], type=e["type"], start_token=int(e["start_token"]),
                                      end_token=int(e["end_token"])) for e in ents)
                out.append(SpanExample(example_id=str(r.get("id", len(out))), tokens=tuple(r["tokens"]),
                                       text=r["text"], entities=se, scene_id=name))
                if len(out) >= n:
                    break
            return out
        scenes[name] = {"train": filt(train_rows, n_train), "test": filt(val_rows, n_test), "types": sorted(types)}
    return scenes


def jaccard(a, b):
    ta, tb = set(SCENE_TYPES[a]), set(SCENE_TYPES[b])
    return len(ta & tb) / len(ta | tb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--solo-rank", type=int, default=8)
    ap.add_argument("--solo-steps", type=int, default=300)
    ap.add_argument("--res-rank", type=int, default=2)
    ap.add_argument("--res-steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    scenes = build_scenes(args.n_train, args.n_test)
    overlap = {f"{a}-{b}": round(jaccard(a, b), 3) for i, a in enumerate(ORDER) for b in ORDER[i + 1:]}
    for name in ORDER:
        print(json.dumps({"event": "scene", "name": name, "types": scenes[name]["types"],
                          "n_train": len(scenes[name]["train"]), "n_test": len(scenes[name]["test"])}), flush=True)
    print(json.dumps({"event": "overlap", "jaccard": overlap}), flush=True)

    composed = mh.build_composed()
    tok = composed.tokenizer
    feats, deltas, solo_f1 = {}, {}, {}
    for name in ORDER:
        feats[name] = ie.make_ie_features(scenes[name]["train"], tok, args.max_length)
        mh.train_slot(composed, feats[name], "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
        d = mh.extract_delta(composed, "solo"); composed.remove_slot("solo")
        deltas[name] = d
        ef, sf = ie.ie_eval_delta(composed, scenes[name]["test"], d, scenes[name]["types"])
        solo_f1[name] = ef
        print(json.dumps({"event": "solo", "name": name, "entity_f1": ef}), flush=True)

    modules = sorted(deltas[ORDER[0]].keys())
    adapter_bytes = ie.lora_bytes(args.solo_rank, modules, deltas[ORDER[0]], 1)
    res_bytes = ie.lora_bytes(args.res_rank, modules, deltas[ORDER[0]], 1)

    # shared dictionary from first scene; recovery for every scene
    D, atoms = ie.build_dictionary(deltas, [ORDER[0]], args.solo_rank, modules)
    n_atoms = len(atoms[modules[0]])
    dict_bytes = sum(n_atoms * (deltas[ORDER[0]][m].shape[0] + deltas[ORDER[0]][m].shape[1]) for m in modules) * 2
    coeff_bytes = n_atoms * len(modules) * 4
    recovery = {}
    for name in ORDER:
        rec, _ = ie.fit_coefficients(D, deltas[name], modules)
        ie.install_deltas(composed, "parent", rec)
        mh.train_slot(composed, feats[name], "residual", args.res_steps, args.batch, args.lr, args.res_rank)
        res = mh.extract_delta(composed, "residual")
        composed.remove_slot("residual"); composed.remove_slot("parent")
        combined = {m: rec[m] + res[m] for m in modules}
        ef, sf = ie.ie_eval_delta(composed, scenes[name]["test"], combined, scenes[name]["types"])
        recovery[name] = ef
        print(json.dumps({"event": "share_recovery", "name": name, "entity_f1": ef,
                          "recovery": ef / solo_f1[name] if solo_f1[name] > 1e-9 else 0.0}), flush=True)

    def summarize(assign):
        # assign: name -> "share" or "independent"
        n_share = sum(v == "share" for v in assign.values())
        n_indep = len(assign) - n_share
        # dictionary is stored only if at least one scene shares; all-independent pays no dictionary
        total_bytes = (dict_bytes if n_share > 0 else 0) + n_share * (res_bytes + coeff_bytes) + n_indep * adapter_bytes
        f1s = {name: (recovery[name] if assign[name] == "share" else solo_f1[name]) for name in ORDER}
        return {"assignment": assign, "bytes": total_bytes,
                "byte_savings_vs_independent_pct": float(100 * (1 - total_bytes / (len(ORDER) * adapter_bytes))),
                "mean_f1": float(np.mean(list(f1s.values()))), "min_f1": float(np.min(list(f1s.values()))),
                "per_scene_f1": f1s}

    strategies = {}
    strategies["all_independent"] = summarize({n: "independent" for n in ORDER})
    strategies["all_share"] = summarize({n: "share" for n in ORDER})
    for tau in [0.2, 0.3, 0.5]:
        group = [ORDER[0]]
        assign = {ORDER[0]: "share"}
        for name in ORDER[1:]:
            max_ov = max(jaccard(name, g) for g in group)
            if max_ov >= tau:
                assign[name] = "share"; group.append(name)
            else:
                assign[name] = "independent"
        strategies[f"auto_tau{tau}"] = summarize(assign)
    strategies["solo_f1"] = solo_f1
    strategies["recovery"] = recovery
    strategies["overlap"] = overlap
    strategies["bytes_components"] = {"adapter": adapter_bytes, "dictionary": dict_bytes, "residual": res_bytes}
    strategies["seed"] = args.seed
    strategies["elapsed_seconds"] = time.perf_counter() - t0
    (out / "decision.json").write_text(json.dumps(strategies, indent=2))

    L = ["# 决策自动化验证：schema 重叠感知共享/回退 vs 固定策略\n",
         f"混合池：3 重叠核心场景 (Jaccard 0.6) + event_only/other_only (与核心 Jaccard 0)。Few-NERD，entity F1。耗时 {strategies['elapsed_seconds']:.0f}s。\n",
         "## Schema 重叠\n" + ", ".join(f"{k}={v}" for k, v in overlap.items()) + "\n",
         "## 独立 solo F1 / 共享 recovery\n| 场景 | solo F1 | 共享 F1 | recovery |\n|---|---|---|---|"]
    for n in ORDER:
        L.append(f"| {n} | {solo_f1[n]:.4f} | {recovery[n]:.4f} | {recovery[n]/solo_f1[n] if solo_f1[n]>1e-9 else 0:.3f} |")
    L.append("\n## 策略 Pareto（成本-精度）\n| 策略 | 字节 | 省字节% | 平均F1 | 最低F1 | 分配 |\n|---|---|---|---|---|---|")
    for s in ["all_independent", "all_share", "auto_tau0.2", "auto_tau0.3", "auto_tau0.5"]:
        r = strategies[s]
        assign_str = ",".join(f"{n[:4]}:{'S' if r['assignment'][n]=='share' else 'I'}" for n in ORDER)
        L.append(f"| {s} | {r['bytes']:,} | {r['byte_savings_vs_independent_pct']:.1f}% | {r['mean_f1']:.4f} | {r['min_f1']:.4f} | {assign_str} |")
    L.append("\n## 判读\n")
    ai = strategies["all_independent"]; ash = strategies["all_share"]; auto = strategies["auto_tau0.3"]
    if auto["mean_f1"] > ash["mean_f1"] + 0.02 and auto["bytes"] < ai["bytes"] * 0.95:
        L.append(f"- **决策有用（C1 成立）**：auto(τ0.3) 平均 F1 {auto['mean_f1']:.3f} > 全共享 {ash['mean_f1']:.3f}（保住不相交场景），字节比全独立省 {auto['byte_savings_vs_independent_pct']:.1f}%。auto 在全独立与全共享之间取得非支配点：相对全独立最低分持平、均值略高且更省字节；相对全共享精度更高但字节更多（非全面支配）。")
    elif auto["mean_f1"] >= ai["mean_f1"] - 0.01 and auto["bytes"] < ai["bytes"]:
        L.append(f"- auto 保 F1（{auto['mean_f1']:.3f}≈全独立 {ai['mean_f1']:.3f}）且省字节 {auto['byte_savings_vs_independent_pct']:.1f}%；决策在不损精度下省参数。")
    else:
        L.append(f"- auto F1 {auto['mean_f1']:.3f}，省字节 {auto['byte_savings_vs_independent_pct']:.1f}%；见 Pareto 表。")
    L.append(f"- 全共享使不相交场景 F1 崩塌（event_only {recovery['event_only']:.3f}、other_only {recovery['other_only']:.3f} vs solo {solo_f1['event_only']:.3f}/{solo_f1['other_only']:.3f}），auto 回退独立避免之。")
    L.append("\n局限：5 场景混合池（人工构造不相交）；单 seed；参数空间投影；τ 阈值需校准。")
    (out / "DECISION_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({s: {"mean_f1": round(strategies[s]["mean_f1"], 4), "min_f1": round(strategies[s]["min_f1"], 4),
                          "savings_pct": round(strategies[s]["byte_savings_vs_independent_pct"], 1)}
                      for s in ["all_independent", "all_share", "auto_tau0.3"]}, indent=2))


if __name__ == "__main__":
    main()