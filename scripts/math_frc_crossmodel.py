#!/usr/bin/env python3
"""Cross-model compatibility test: FRC's model-invariance vs parameter cosine.

Parameter cosine is ill-defined across models (different parameter spaces/shapes);
FRC measures function (attention-output response) and should transfer. Tests whether
FRC computed on M1 (LLaMA-3.2-1B) predicts sharing recovery on M2 (Qwen2.5-1.5B-Instruct)
better than parameter cosine on M1 does — and whether the FRC compatibility structure
is more model-consistent than the parameter structure.

M2 trained fresh (8 tasks x seeds, rank8 solo, FRC-math, param, tight rank2/100 recovery).
M1 reused: taskprobe FRC-math/parameter + tight recovery (same rank8 solo adapters).

Analysis (per ordered pair, averaged across seeds):
  within-M2:    corr(FRC_M2, rec_M2), corr(param_M2, rec_M2)
  consistency:  corr(FRC_M1, FRC_M2), corr(param_M1, param_M2)
  cross-pred:   corr(FRC_M1, rec_M2) vs corr(param_M1, rec_M2)   <-- key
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("mh", ROOT / "scripts/math_frc_experiment.py")
mh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mh)

TASKS = ["add3", "add4", "mul22", "div2", "chain", "sub3", "mixed", "reverse"]
OPAIRS = [f"{a}->{b}" for a in TASKS for b in TASKS if a != b]
MATH_CAL = ROOT / "specs/calibration_math.jsonl"


def flat(d):
    return torch.cat([d[m].reshape(-1) for m in sorted(d)])


def train_m2_seed(model_path, out, seed, solo_steps, res_rank, res_steps, batch, lr, rank):
    from scfc_lora.lora_composition import ComposedLM
    from scfc_select_v3.jvp_signatures import JVPSignatureBank
    from scfc_select_v2.evaluate import install_deltas
    sd = out / f"seed_{seed}"; sd.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    data = {t: {"train": mh.gen_task(t, 1200, seed=seed * 100 + hash(t) % 97),
                "test": mh.gen_task(t, 300, seed=seed * 100 + hash(t) % 97 + 1)} for t in TASKS}
    (sd / "data.json").write_text(json.dumps(data))
    composed = ComposedLM.from_pretrained(model_path, device="cuda:0", torch_dtype="bfloat16", local_files_only=True)
    tok = composed.tokenizer
    deltas, solo_acc, feats = {}, {}, {}
    for t in TASKS:
        feats[t] = mh.make_features(data[t]["train"], tok)
        mh.train_slot(composed, feats[t], "solo", solo_steps, batch, lr, rank)
        d = mh.extract_delta(composed, "solo"); composed.remove_slot("solo")
        deltas[t] = d
        solo_acc[t] = mh.eval_delta(composed, data[t]["test"], d)
        print(json.dumps({"event": "solo", "seed": seed, "task": t, "acc": solo_acc[t]}), flush=True)
    # sharing recovery FIRST (no JVP bank clones)
    recovery = {}
    for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        install_deltas(composed, "parent", deltas[a])
        mh.train_slot(composed, feats[b_], "residual", res_steps, batch, lr, res_rank)
        res = mh.extract_delta(composed, "residual")
        composed.remove_slot("residual"); composed.remove_slot("parent")
        combined = {m: deltas[a][m] + res[m] for m in composed.modules}
        acc = mh.eval_delta(composed, data[b_]["test"], combined)
        k = f"{a}->{b_}"
        recovery[k] = acc / solo_acc[b_] if solo_acc[b_] > 1e-9 else 0.0
        (sd / "truth.json").write_text(json.dumps({"solo_acc": solo_acc, "recovery": recovery}))
    print(json.dumps({"event": "sharing_done", "seed": seed}), flush=True)
    # FRC-math + param
    bank = JVPSignatureBank(composed, sd / "jvp_cache", calibration_path=str(MATH_CAL))
    phi = {}
    for t in TASKS:
        sig = bank.delta_signatures(deltas[t])
        phi[t] = torch.cat([sig[k].detach().float().cpu().reshape(-1) for k in sorted(sig)])
    P = {"frc_math": {}, "parameter": {}}
    for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        k = f"{a}->{b_}"
        P["frc_math"][k] = mh.cosine(phi[a], phi[b_])
        P["parameter"][k] = mh.cosine(flat(deltas[a]), flat(deltas[b_]))
    (sd / "predictors.json").write_text(json.dumps(P, indent=2))
    print(json.dumps({"event": "pred_done", "seed": seed}), flush=True)
    return P, recovery


def avg_across_seeds(dirs, key, sub):
    """Average a per-pair quantity across seeds."""
    vals = {k: [] for k in OPAIRS}
    for d in dirs:
        obj = json.loads((d / sub).read_text())
        src = obj[key] if key else obj
        for k in OPAIRS:
            vals[k].append(src[k])
    return {k: float(np.mean(v)) for k, v in vals.items()}


def corr(x, y):
    x = np.array([x[k] for k in OPAIRS]); y = np.array([y[k] for k in OPAIRS])
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def boot_corr_diff(xa, xb, y, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    xa = np.array([xa[k] for k in OPAIRS]); xb = np.array([xb[k] for k in OPAIRS]); y = np.array([y[k] for k in OPAIRS])
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        ra = spearmanr(xa[idx], y[idx]).correlation; rb = spearmanr(xb[idx], y[idx]).correlation
        if np.isfinite(ra) and np.isfinite(rb):
            diffs.append(ra - rb)
    d = np.array(diffs)
    return {"mean": float(d.mean()), "ci_low": float(np.percentile(d, 2.5)),
            "ci_high": float(np.percentile(d, 97.5)), "p_gt0": float((d > 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-model", required=True)
    ap.add_argument("--m1-taskprobe", required=True, type=Path)
    ap.add_argument("--m1-tight", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", default="13,42,123")
    ap.add_argument("--solo-steps", type=int, default=300)
    ap.add_argument("--res-rank", type=int, default=2)
    ap.add_argument("--res-steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.perf_counter()

    m2_dirs = []
    for s in seeds:
        train_m2_seed(args.qwen_model, out, s, args.solo_steps, args.res_rank, args.res_steps, args.batch, args.lr, args.rank)
        m2_dirs.append(out / f"seed_{s}")

    # M1 (reuse): FRC-math/param from taskprobe, recovery from tight
    m1_dirs = [args.m1_taskprobe / f"seed_{s}" for s in seeds]
    m1_tight_dirs = [args.m1_tight / f"seed_{s}" for s in seeds]
    frc_m1 = avg_across_seeds(m1_dirs, "frc_math", "predictors.json")
    par_m1 = avg_across_seeds(m1_dirs, "parameter", "predictors.json")
    rec_m1 = avg_across_seeds(m1_tight_dirs, "recovery", "truth.json")
    frc_m2 = avg_across_seeds(m2_dirs, "frc_math", "predictors.json")
    par_m2 = avg_across_seeds(m2_dirs, "parameter", "predictors.json")
    rec_m2 = avg_across_seeds(m2_dirs, "recovery", "truth.json")

    res = {
        "within_M2": {"frc_vs_rec": corr(frc_m2, rec_m2), "param_vs_rec": corr(par_m2, rec_m2)},
        "within_M1": {"frc_vs_rec": corr(frc_m1, rec_m1), "param_vs_rec": corr(par_m1, rec_m1)},
        "cross_model_consistency": {"frc_M1_vs_M2": corr(frc_m1, frc_m2), "param_M1_vs_M2": corr(par_m1, par_m2)},
        "cross_model_prediction": {
            "frc_M1_vs_rec_M2": corr(frc_m1, rec_m2), "param_M1_vs_rec_M2": corr(par_m1, rec_m2),
            "frc_M2_vs_rec_M1": corr(frc_m2, rec_m1), "param_M2_vs_rec_M1": corr(par_m2, rec_m1)},
        "rec_M2_std": float(np.std([rec_m2[k] for k in OPAIRS])),
        "rec_M1_std": float(np.std([rec_m1[k] for k in OPAIRS])),
    }
    res["bootstrap_crosspred_frc_minus_param"] = boot_corr_diff(frc_m1, par_m1, rec_m2)
    res["elapsed_seconds"] = time.perf_counter() - t0
    (out / "crossmodel.json").write_text(json.dumps(res, indent=2))
    (out / "pair_values.json").write_text(json.dumps(
        {"frc_m1": frc_m1, "par_m1": par_m1, "rec_m1": rec_m1,
         "frc_m2": frc_m2, "par_m2": par_m2, "rec_m2": rec_m2}, indent=2))

    L = ["# 跨模型兼容性对照：LLaMA-3.2-1B (M1) ↔ Qwen2.5-1.5B-Instruct (M2)\n",
         f"FRC 数学探针；紧预算 recovery；rank8 solo；种子 {seeds}。耗时 {res['elapsed_seconds']:.0f}s。\n",
         "参数 cosine 跨模型病态（参数空间/形状不同）；FRC 量函数响应，应可迁移。每有序对跨种子平均，56 对。\n",
         "## 模型内相关（FRC/param vs 本模型 recovery）\n",
         "| 模型 | FRC | param | recovery std |",
         "|---|---|---|---|",
         f"| M1 LLaMA | {res['within_M1']['frc_vs_rec']:+.3f} | {res['within_M1']['param_vs_rec']:+.3f} | {res['rec_M1_std']:.3f} |",
         f"| M2 Qwen | {res['within_M2']['frc_vs_rec']:+.3f} | {res['within_M2']['param_vs_rec']:+.3f} | {res['rec_M2_std']:.3f} |",
         "\n## 跨模型信号一致性（M1 vs M2 的成对相似度结构）\n",
         f"- FRC_M1 vs FRC_M2: {res['cross_model_consistency']['frc_M1_vs_M2']:+.3f}",
         f"- param_M1 vs param_M2: {res['cross_model_consistency']['param_M1_vs_M2']:+.3f}",
         "\n## 跨模型预测（关键：M1 信号预测 M2 recovery）\n",
         "| 预测 | Spearman |",
         "|---|---|",
         f"| FRC_M1 → rec_M2 | {res['cross_model_prediction']['frc_M1_vs_rec_M2']:+.3f} |",
         f"| param_M1 → rec_M2 | {res['cross_model_prediction']['param_M1_vs_rec_M2']:+.3f} |",
         f"| FRC_M2 → rec_M1 | {res['cross_model_prediction']['frc_M2_vs_rec_M1']:+.3f} |",
         f"| param_M2 → rec_M1 | {res['cross_model_prediction']['param_M2_vs_rec_M1']:+.3f} |",
         f"\nbootstrap (FRC_M1−param_M1)→rec_M2: {res['bootstrap_crosspred_frc_minus_param']}\n",
         "## 判读\n"]
    cp = res["cross_model_prediction"]; b = res["bootstrap_crosspred_frc_minus_param"]
    if cp["frc_M1_vs_rec_M2"] > cp["param_M1_vs_rec_M2"] + 0.1 and b["p_gt0"] > 0.8:
        L.append("- **FRC 跨模型预测优于参数 cosine**：FRC 模型不变性成立，是相对参数 cosine 的真实独特价值。")
    elif cp["frc_M1_vs_rec_M2"] > cp["param_M1_vs_rec_M2"]:
        L.append("- FRC 跨模型预测方向上优于参数 cosine，但差距小/未显著；需更多种子或更难任务。")
    else:
        L.append("- FRC 跨模型预测未优于参数 cosine；模型不变性优势未获支持。")
    L.append(f"- 信号一致性：FRC {res['cross_model_consistency']['frc_M1_vs_M2']:+.3f} vs param {res['cross_model_consistency']['param_M1_vs_M2']:+.3f}（FRC 更一致则支持不变性）。")
    L.append(f"- M2 recovery std {res['rec_M2_std']:.3f}（Qwen 多数任务易，方差可能受限）。")
    L.append("\n局限：Qwen 数学较强致 recovery 压缩；合成算术；3 种子；FRC 投影含模型隐藏维（M1=2048,M2=1536），跨模型 cosine 解释需谨慎，故主分析用成对结构相关而非原始签名 cosine。")
    (out / "CROSSMODEL_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()