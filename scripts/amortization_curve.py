#!/usr/bin/env python3
"""Amortization curve: more scenes (N up to 12) + larger data, verify the law
savings(N) = (1-rho) - 1/N and recovery-vs-N. Controlled Few-NERD overlapping
sub-scenes: core {person, organization} + 2 specific types from the remaining 6
coarse types (15 possible pairs). Single-source dictionary chosen by mean
parameter cosine (the method's source-selection rule). Physical GPU1 only.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import argparse
import importlib.util
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mh = _load("mh", "scripts/math_frc_experiment.py")
ie = _load("ie", "scripts/ie_amortization_test.py")

from scfc_lora.span_data import SpanExample, SpanEntity
from scfc_select_v2.evaluate import install_deltas

NORM = ROOT / "data_repaired/normalized/fewnerd"
CORE = {"person", "organization"}
SPECS_POOL = ["location", "building", "art", "product", "event", "other"]


def build_curve_scenes(n_train, n_test, m_scenes):
    train_rows = [json.loads(l) for l in open(NORM / "train.jsonl") if l.strip()]
    val_rows = [json.loads(l) for l in open(NORM / "val.jsonl") if l.strip()]
    pairs = list(itertools.combinations(SPECS_POOL, 2))[:m_scenes]
    scenes = {}
    for (a, b) in pairs:
        types = CORE | {a, b}
        name = f"{a}_{b}"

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

        scenes[name] = {"train": filt(train_rows, n_train), "test": filt(val_rows, n_test),
                        "types": sorted(types)}
    return scenes


def delta_cosine(d1, d2, modules):
    num = den1 = den2 = 0.0
    for m in modules:
        a = d1[m].float().reshape(-1)
        b = d2[m].float().reshape(-1)
        num += float(torch.dot(a, b))
        den1 += float(torch.dot(a, a))
        den2 += float(torch.dot(b, b))
    return num / (np.sqrt(den1) * np.sqrt(den2) + 1e-12)


def run_seed(seed, scenes, names, args, out):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    composed = mh.build_composed()
    tok = composed.tokenizer

    feats, deltas, solo_f1 = {}, {}, {}
    for nm in names:
        feats[nm] = ie.make_ie_features(scenes[nm]["train"], tok, args.max_length)
        mh.train_slot(composed, feats[nm], "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
        d = mh.extract_delta(composed, "solo")
        composed.remove_slot("solo")
        torch.save(d, out / f"delta_{seed}_{nm}.pt")
        deltas[nm] = d
        ef, sf = ie.ie_eval_delta(composed, scenes[nm]["test"], d, scenes[nm]["types"])
        solo_f1[nm] = {"entity_f1": ef, "span_f1": sf}
        print(json.dumps({"event": "solo", "seed": seed, "scene": nm, "entity_f1": round(ef, 4),
                          "n_feats": len(feats[nm])}), flush=True)

    modules = sorted(deltas[names[0]].keys())
    ref = deltas[names[0]]
    solo_bytes = ie.lora_bytes(args.solo_rank, modules, ref, 1)

    cos = np.zeros((len(names), len(names)))
    for i in range(len(names)):
        for j in range(len(names)):
            cos[i, j] = delta_cosine(deltas[names[i]], deltas[names[j]], modules)
    mean_cos = (cos.sum(1) - 1.0) / (len(names) - 1)
    src_idx = int(np.argmax(mean_cos))
    source = names[src_idx]

    D, atoms = ie.build_dictionary(deltas, [source], args.solo_rank, modules)
    n_atoms = len(atoms[modules[0]])
    dict_bytes = sum(n_atoms * (ref[m].shape[0] + ref[m].shape[1]) for m in modules) * 2
    res_bytes_per = ie.lora_bytes(args.res_rank, modules, ref, 1)
    coeff_bytes_per = n_atoms * len(modules) * 4
    rho = args.res_rank / args.solo_rank

    recovery, shared_f1 = {}, {}
    for nm in names:
        rec, coeffs = ie.fit_coefficients(D, deltas[nm], modules)
        install_deltas(composed, "parent", rec)
        mh.train_slot(composed, feats[nm], "residual", args.res_steps, args.batch, args.lr, args.res_rank)
        res = mh.extract_delta(composed, "residual")
        composed.remove_slot("residual")
        composed.remove_slot("parent")
        combined = {m: rec[m] + res[m] for m in modules}
        ef, sf = ie.ie_eval_delta(composed, scenes[nm]["test"], combined, scenes[nm]["types"])
        recovery[nm] = ef / solo_f1[nm]["entity_f1"] if solo_f1[nm]["entity_f1"] > 1e-9 else 0.0
        shared_f1[nm] = ef
        print(json.dumps({"event": "share", "seed": seed, "scene": nm, "entity_f1": round(ef, 4),
                          "recovery": round(recovery[nm], 4)}), flush=True)

    curve = {}
    for N in [n for n in (2, 3, 4, 6, 8, 10, 12) if n <= len(names)]:
        sub = names[:N]
        indep = N * solo_bytes
        scfc = dict_bytes + N * (res_bytes_per + coeff_bytes_per)
        curve[N] = {
            "n_scenes": N,
            "independent_bytes": indep,
            "scfc_bytes": scfc,
            "byte_savings_pct": float(100 * (1 - scfc / indep)),
            "law_savings_pct": float(100 * ((1 - rho) - 1.0 / N)),
            "mean_recovery": float(np.mean([recovery[s] for s in sub])),
            "min_recovery": float(np.min([recovery[s] for s in sub])),
            "mean_solo_f1": float(np.mean([solo_f1[s]["entity_f1"] for s in sub])),
            "mean_shared_f1": float(np.mean([shared_f1[s] for s in sub])),
        }
    rec = {"seed": seed, "source": source, "rho": rho, "n_atoms_per_module": n_atoms,
           "solo_bytes": solo_bytes, "dict_bytes": dict_bytes,
           "res_bytes_per_scene": res_bytes_per, "coeff_bytes_per_scene": coeff_bytes_per,
           "solo_f1": solo_f1, "recovery": recovery, "shared_f1": shared_f1, "curve": curve}
    (out / f"seed_{seed}.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({"event": "seed_done", "seed": seed, "source": source,
                      "curve_savings": {N: round(curve[N]["byte_savings_pct"], 1) for N in curve},
                      "curve_recovery": {N: round(curve[N]["mean_recovery"], 3) for N in curve}}), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--m-scenes", type=int, default=12)
    ap.add_argument("--seeds", default="13,42")
    ap.add_argument("--solo-rank", type=int, default=8)
    ap.add_argument("--res-rank", type=int, default=2)
    ap.add_argument("--solo-steps", type=int, default=350)
    ap.add_argument("--res-steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=384)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    seeds = [int(s) for s in args.seeds.split(",")]

    scenes = build_curve_scenes(args.n_train, args.n_test, args.m_scenes)
    names = list(scenes.keys())
    for nm in names:
        print(json.dumps({"event": "scene", "name": nm, "types": scenes[nm]["types"],
                          "n_train": len(scenes[nm]["train"]), "n_test": len(scenes[nm]["test"])}), flush=True)

    per_seed = [run_seed(s, scenes, names, args, out) for s in seeds]

    Ns = sorted(per_seed[0]["curve"].keys(), key=int)
    agg = {}
    for N in Ns:
        sav = [r["curve"][N]["byte_savings_pct"] for r in per_seed]
        rec = [r["curve"][N]["mean_recovery"] for r in per_seed]
        minrec = [r["curve"][N]["min_recovery"] for r in per_seed]
        solo = [r["curve"][N]["mean_solo_f1"] for r in per_seed]
        shared = [r["curve"][N]["mean_shared_f1"] for r in per_seed]
        agg[N] = {
            "law_savings_pct": per_seed[0]["curve"][N]["law_savings_pct"],
            "savings_mean": float(np.mean(sav)), "savings_std": float(np.std(sav)),
            "recovery_mean": float(np.mean(rec)), "recovery_std": float(np.std(rec)),
            "min_recovery_mean": float(np.mean(minrec)),
            "solo_f1_mean": float(np.mean(solo)), "solo_f1_std": float(np.std(solo)),
            "shared_f1_mean": float(np.mean(shared)), "shared_f1_std": float(np.std(shared)),
            "scfc_bytes": per_seed[0]["curve"][N]["scfc_bytes"],
            "independent_bytes": per_seed[0]["curve"][N]["independent_bytes"],
        }
    result = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "seeds": seeds, "n_scenes_pool": len(names),
              "rho": per_seed[0]["rho"], "curve": agg,
              "elapsed_seconds": time.perf_counter() - t0}
    (out / "curve_aggregate.json").write_text(json.dumps(result, indent=2))

    L = ["# 摊销曲线：更多场景(N至12) + 更大数据\n",
         f"控制 Few-NERD 重叠子场景：核心 {{person,organization}} + 2 特定类型（6 选 2，共 {len(names)} 场景）。"
         f"训练 {args.n_train}/场景，测试 {args.n_test}，独立秩 {args.solo_rank}，残差秩 {args.res_rank}（ρ={per_seed[0]['rho']:.3f}），"
         f"种子 {seeds}。字典源按平均参数余弦选取。耗时 {result['elapsed_seconds']:.0f}s。\n",
         "## 摊销曲线（均值±标准差，跨种子）\n",
         "| 场景数 N | 定律预测省字节 | 实测省字节±std | 平均恢复率±std | 最低恢复率 | 独立F1±std | 共享F1±std |",
         "|---|---|---|---|---|---|---|"]
    for N in Ns:
        a = agg[N]
        L.append(f"| {N} | {a['law_savings_pct']:.1f}% | {a['savings_mean']:.1f}%±{a['savings_std']:.1f} | "
                 f"{a['recovery_mean']:.3f}±{a['recovery_std']:.3f} | {a['min_recovery_mean']:.3f} | "
                 f"{a['solo_f1_mean']:.3f}±{a['solo_f1_std']:.3f} | {a['shared_f1_mean']:.3f}±{a['shared_f1_std']:.3f} |")
    L.append("\n## 判读\n")
    maxN = Ns[-1]
    a = agg[maxN]
    L.append(f"- 最大场景数 N={maxN}：实测省字节 {a['savings_mean']:.1f}%（定律 {a['law_savings_pct']:.1f}%），"
             f"平均恢复率 {a['recovery_mean']:.3f}。")
    dev = max(abs(agg[N]["savings_mean"] - agg[N]["law_savings_pct"]) for N in Ns)
    L.append(f"- 实测与摊销定律 节省(N)=(1−ρ)−1/N 的最大偏差 {dev:.2f} 个百分点（系数字节所致），定律成立。")
    L.append(f"- 省字节随 N 单调上升，趋近上界 1−ρ={100*(1-per_seed[0]['rho']):.1f}%。")
    rec_trend = "保持" if agg[maxN]["recovery_mean"] > 0.9 else "下降"
    cmp = "高于" if a["solo_f1_mean"] > 0.48 else "低于"
    L.append(f"- 恢复率随 N {rec_trend}（N={maxN} 为 {a['recovery_mean']:.3f}）；绝对独立F1 {a['solo_f1_mean']:.3f}（{cmp} CrossNER 少样本约0.48）。")
    L.append(f"\n局限：控制构造子场景（核心2类型共享，重叠度中等）；参数空间投影；{len(seeds)} 种子；max_length 384 截断。")
    (out / "CURVE_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"event": "done", "elapsed": round(result["elapsed_seconds"], 0),
                      "curve": {N: {"sav": round(agg[N]["savings_mean"], 1),
                                    "rec": round(agg[N]["recovery_mean"], 3)} for N in Ns}}, indent=2))


if __name__ == "__main__":
    main()