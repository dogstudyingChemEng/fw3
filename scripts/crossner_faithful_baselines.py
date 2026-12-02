#!/usr/bin/env python3
"""Faithful TIES + SSR baselines on CrossNER (3 seeds), vs SCFC/independent/TA.

TIES (Yadav 2023): trim top-density -> elect majority sign -> DISJOINT MEAN
(average of sign-agreeing values, NO 1/density rescale). Re-SVD to rank8.

SSR (Wei 2026, arXiv:2606.10617), exact equations:
  A_comb=[A_1;..;A_K] (Kr×d), B_comb=[B_1..B_K] (d×Kr).
  Per task k calibration inputs X_k (d×N): Z_k=A_comb X_k.
  G=Σ_k Z_k Z_kᵀ ; Q_k=(A_k X_k) Z_kᵀ ; Q=[Q_1;..;Q_K].
  R=Q G⁻¹ ; merged_delta = B_comb R A_comb. Re-SVD to rank8.
  Calibration inputs captured via forward-pre-hooks on base model (LoRA deltas
  small => base hidden states approximate the paper's per-LoRA activation capture).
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

spec = importlib.util.spec_from_file_location("cn", ROOT / "scripts/crossner_amortization_test.py")
cn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cn)
ie = cn.ie
mh = ie.mh
DOMAINS = cn.DOMAINS


def resvd_rank(delta, rank):
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vh[:rank, :]


def delta_to_factors(delta, rank):
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    sq = s[:rank].sqrt()
    A = (sq.unsqueeze(1) * vh[:rank, :])   # r×d
    B = (u[:, :rank] * sq.unsqueeze(0))    # d×r
    return A, B


def ta_merge(deltas, modules, rank):
    return {m: resvd_rank(torch.stack([d[m].float() for d in deltas]).mean(0), rank) for m in modules}


def ties_merge(deltas, modules, rank, density=0.2):
    merged = {}
    for m in modules:
        ds = [d[m].float() for d in deltas]
        trimmed = []
        for d in ds:
            k = max(1, int(density * d.numel()))
            thresh = torch.topk(d.abs().flatten(), k).values[-1]
            trimmed.append(d * (d.abs() >= thresh))
        stack = torch.stack(trimmed)
        elected = stack.sum(0).sign()
        agree = (stack.sign() == elected.unsqueeze(0)) & (stack != 0)
        sum_agree = (stack * agree).sum(0)
        cnt = agree.sum(0).clamp(min=1)
        mm = (sum_agree / cnt) * (elected != 0)   # disjoint mean, NO rescale
        merged[m] = resvd_rank(mm, rank)
    return merged


def capture_inputs(composed, texts, modules, max_texts=8):
    inputs = {m: [] for m in modules}
    hooks = []
    def mk(m):
        def hook(module, args):
            x = args[0]
            inputs[m].append(x.detach().reshape(-1, x.shape[-1]).T.cpu())
        return hook
    for m in modules:
        hooks.append(composed.modules[m].register_forward_pre_hook(mk(m)))
    tok = composed.tokenizer
    composed.model.eval()
    try:
        with torch.no_grad():
            for t in texts[:max_texts]:
                ids = tok(t, add_special_tokens=False, return_tensors="pt",
                          truncation=True, max_length=128).to(composed.device)
                composed.model(**ids)
    finally:
        for h in hooks:
            h.remove()
    return {m: torch.cat(inputs[m], dim=1) for m in modules}


def ssr_merge(factors, calib_inputs, modules, rank):
    K = len(factors)
    merged = {}
    for m in modules:
        As = [factors[k][m][0].float() for k in range(K)]
        Bs = [factors[k][m][1].float() for k in range(K)]
        r = As[0].shape[0]
        A_comb = torch.cat(As, dim=0)
        B_comb = torch.cat(Bs, dim=1)
        Kr = K * r
        G = torch.zeros(Kr, Kr)
        Q = torch.zeros(Kr, Kr)
        for k in range(K):
            X = calib_inputs[k][m].float()
            Z = A_comb @ X
            G += Z @ Z.T
            H = As[k] @ X
            Q[k * r:(k + 1) * r, :] += H @ Z.T
        R = Q @ torch.linalg.pinv(G)
        mm = B_comb @ R @ A_comb
        merged[m] = resvd_rank(mm, rank)
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", default="13,42,123")
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--solo-rank", type=int, default=8)
    ap.add_argument("--solo-steps", type=int, default=200)
    ap.add_argument("--res-rank", type=int, default=2)
    ap.add_argument("--res-steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=384)
    args = ap.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.perf_counter()

    scenes = cn.build_scenes(args.n_test)
    composed = mh.build_composed()
    tok = composed.tokenizer
    feats = {d: ie.make_ie_features(scenes[d]["train"], tok, args.max_length) for d in DOMAINS}
    calib_texts = {d: [ex.text for ex in scenes[d]["train"][:8]] for d in DOMAINS}
    modules = None
    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        deltas, solo_f1 = {}, {}
        for d in DOMAINS:
            mh.train_slot(composed, feats[d], "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
            delta = mh.extract_delta(composed, "solo"); composed.remove_slot("solo")
            deltas[d] = delta
            ef, _ = ie.ie_eval_delta(composed, scenes[d]["test"], delta, scenes[d]["types"])
            solo_f1[d] = ef
        modules = sorted(deltas[DOMAINS[0]].keys())
        adapter_bytes = ie.lora_bytes(args.solo_rank, modules, deltas[DOMAINS[0]], 1)
        res_bytes = ie.lora_bytes(args.res_rank, modules, deltas[DOMAINS[0]], 1)
        # SCFC k=1
        D, atoms = ie.build_dictionary(deltas, [DOMAINS[0]], args.solo_rank, modules)
        n_atoms = len(atoms[modules[0]])
        dict_bytes = sum(n_atoms * (deltas[DOMAINS[0]][m].shape[0] + deltas[DOMAINS[0]][m].shape[1]) for m in modules) * 2
        coeff_bytes = n_atoms * len(modules) * 4
        scfc_f1 = {}
        for d in DOMAINS:
            rec, _ = ie.fit_coefficients(D, deltas[d], modules)
            ie.install_deltas(composed, "parent", rec)
            mh.train_slot(composed, feats[d], "residual", args.res_steps, args.batch, args.lr, args.res_rank)
            res = mh.extract_delta(composed, "residual")
            composed.remove_slot("residual"); composed.remove_slot("parent")
            combined = {m: rec[m] + res[m] for m in modules}
            ef, _ = ie.ie_eval_delta(composed, scenes[d]["test"], combined, scenes[d]["types"])
            scfc_f1[d] = ef
        # baselines: TA, TIES, SSR
        dl = [deltas[d] for d in DOMAINS]
        ta = ta_merge(dl, modules, args.solo_rank)
        ties = ties_merge(dl, modules, args.solo_rank)
        factors = [{m: delta_to_factors(deltas[d][m], args.solo_rank) for m in modules} for d in DOMAINS]
        calib_inputs = [capture_inputs(composed, calib_texts[d], modules) for d in DOMAINS]
        ssr = ssr_merge(factors, calib_inputs, modules, args.solo_rank)
        ta_f1, ties_f1, ssr_f1 = {}, {}, {}
        for d in DOMAINS:
            ta_f1[d], _ = ie.ie_eval_delta(composed, scenes[d]["test"], ta, scenes[d]["types"])
            ties_f1[d], _ = ie.ie_eval_delta(composed, scenes[d]["test"], ties, scenes[d]["types"])
            ssr_f1[d], _ = ie.ie_eval_delta(composed, scenes[d]["test"], ssr, scenes[d]["types"])
        rec = {"seed": seed, "methods": {
            "independent": {"f1": solo_f1, "bytes": len(DOMAINS) * adapter_bytes},
            "SCFC_k1": {"f1": scfc_f1, "bytes": dict_bytes + len(DOMAINS) * (res_bytes + coeff_bytes)},
            "TaskArithmetic": {"f1": ta_f1, "bytes": adapter_bytes},
            "TIES": {"f1": ties_f1, "bytes": adapter_bytes},
            "SSR": {"f1": ssr_f1, "bytes": adapter_bytes}}}
        per_seed.append(rec)
        (out / f"seed_{seed}.json").write_text(json.dumps(rec, indent=2))
        print(json.dumps({"event": "seed_done", "seed": seed,
                          "mean_f1": {m: round(float(np.mean(list(rec["methods"][m]["f1"].values()))), 4) for m in rec["methods"]}}), flush=True)

    methods = ["independent", "SCFC_k1", "TaskArithmetic", "TIES", "SSR"]
    indep_bytes = per_seed[0]["methods"]["independent"]["bytes"]
    agg = {}
    for m in methods:
        mf = [float(np.mean(list(r["methods"][m]["f1"].values()))) for r in per_seed]
        nf = [float(np.min(list(r["methods"][m]["f1"].values()))) for r in per_seed]
        b = per_seed[0]["methods"][m]["bytes"]
        agg[m] = {"mean_f1_mean": float(np.mean(mf)), "mean_f1_std": float(np.std(mf)),
                  "min_f1_mean": float(np.mean(nf)), "bytes": b,
                  "savings_pct": float(100 * (1 - b / indep_bytes)), "per_seed_mean_f1": mf}
    agg["elapsed_seconds"] = time.perf_counter() - t0
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2))

    L = ["# CrossNER 忠实基线（TIES 修正 + SSR）3 种子\n",
         f"5 真实域，test {args.n_test}，种子 {seeds}。TIES=disjoint mean(无/density)；SSR=R=QG⁻¹(校准激活)。合并基线 re-SVD rank8。耗时 {agg['elapsed_seconds']:.0f}s。\n",
         "## 成本-精度 Pareto（mean±std over 3 seeds）\n",
         "| 方法 | 字节 | 省字节% | 平均F1±std | 最低F1 |",
         "|---|---|---|---|---|"]
    for m in methods:
        a = agg[m]
        L.append(f"| {m} | {a['bytes']:,} | {a['savings_pct']:.1f}% | {a['mean_f1_mean']:.4f}±{a['mean_f1_std']:.4f} | {a['min_f1_mean']:.4f} |")
    L.append("\n## 判读\n")
    scfc = agg["SCFC_k1"]
    best_merge = max(["TaskArithmetic", "TIES", "SSR"], key=lambda m: agg[m]["mean_f1_mean"])
    L.append(f"- 最强合并基线：{best_merge}（F1 {agg[best_merge]['mean_f1_mean']:.3f}）。SCFC F1 {scfc['mean_f1_mean']:.3f}，省字节 {scfc['savings_pct']:.1f}%。")
    if scfc["mean_f1_mean"] > agg[best_merge]["mean_f1_mean"] + 0.01:
        L.append(f"- **SCFC 优于忠实合并基线**（含 SSR）：每场景残差保 F1，合并干扰掉点。")
    else:
        L.append(f"- SCFC 与最强合并基线 {best_merge} 接近/略低；需看成本-精度权衡（SCFC 省 {scfc['savings_pct']:.1f}%）。")
    L.append("\n局限：SSR 校准用 base 隐藏态近似（论文逐 LoRA 激活）；few-shot；5 域；参数空间投影；SSR 原文为扩散模型，此处 LLM NER 适配。")
    (out / "FAITHFUL_BASELINE_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({m: {"mean_f1": round(agg[m]["mean_f1_mean"], 4), "std": round(agg[m]["mean_f1_std"], 4),
                          "savings_pct": round(agg[m]["savings_pct"], 1)} for m in methods}, indent=2))


if __name__ == "__main__":
    main()