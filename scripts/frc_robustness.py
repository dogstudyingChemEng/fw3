#!/usr/bin/env python3
"""Robustness follow-up for the FRC-vs-gradient negative result.

Tests whether the negative result was an artifact of (a) the 3-layer FRC subset
or (b) using symmetric predictors against directional recovery. Reuses the
existing residual-sharing recovery ground truth (no new training/evaluation).

New predictors:
  - frc_full: cosine of FULL 32-module AD-JVP function signatures.
  - source_f1 / target_f1: independent F1 of source/target (directional,
    source-capability hypothesis: sharing benefit is driven by how good a parent
    the source is, not by pairwise similarity).
  - source_norm: L2 norm of the source's full function signature.
  - frc_dir(a->b): cos(a,b) * ||phi_a|| / ||phi_b|| (directional via norms).
Reused: frc_subset, gradient_cos, gradient_l1, parameter, text, schema.

Safety: physical GPU1 only; read-only reuse of campaign adapters; own JVP cache.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCENES = ["conll2003", "scierc", "wnut17", "fewnerd"]
MANIFEST = ROOT / "artifacts/v3_controls_preflight_20261113/splits_seed20261113/manifest.json"
CAMPAIGN = ROOT / "artifacts/v3_controls/recovery_20261115T070834Z"
ADAPTERS = json.loads((CAMPAIGN / "adapters.json").read_text(encoding="utf-8"))
OPAIRS = [f"{a}->{b}" for a in SCENES for b in SCENES if a != b]
UPAIRS = [(a, b) for i, a in enumerate(SCENES) for b in SCENES[i + 1:]]


def cos(a, b):
    x = torch.as_tensor(a).float().reshape(-1)
    y = torch.as_tensor(b).float().reshape(-1)
    d = float(x.norm() * y.norm())
    return 0.0 if d <= 1e-20 else float(torch.dot(x, y) / d)


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan")
    return float(spearmanr(x, y).correlation), float(pearsonr(x, y).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--predictors", required=True, type=Path, help="prior predictors.json")
    ap.add_argument("--ground-truth", required=True, type=Path, help="residual_ground_truth.json")
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    from scfc_select_v3.controls_data import activate_control_splits
    activate_control_splits(MANIFEST)
    from scfc_select_v3.gpu_evaluate import GPUEvaluator
    from scfc_select_v3.jvp_signatures import JVPSignatureBank
    from scfc_lora.shared_baseline import adapter_deltas

    prior = json.loads(args.predictors.read_text())
    gt = json.loads(args.ground_truth.read_text())
    recovery = gt["recovery"]
    indep = gt["independent_f1"]

    evaluator = GPUEvaluator(out / "eval", device="cuda:0", dtype="bfloat16", batch_size=32)
    composed = evaluator.composed
    bank = JVPSignatureBank(composed, out / "jvp_cache_full")

    deltas = {s: adapter_deltas(ADAPTERS[s]) for s in SCENES}
    phi_full = {}
    norms = {}
    for s in SCENES:
        sig = bank.delta_signatures(deltas[s])  # all 32 modules
        phi_full[s] = torch.cat([sig[k].detach().float().cpu().reshape(-1) for k in sorted(sig)])
        norms[s] = float(phi_full[s].norm())
        print(json.dumps({"event": "frc_full_done", "scene": s, "modules": len(sig),
                          "dim": int(phi_full[s].numel()), "norm": norms[s]}), flush=True)

    # build predictor dict over ordered pairs
    P = {n: {} for n in ("frc_full", "frc_subset", "frc_dir", "source_f1", "target_f1",
                         "source_norm", "gradient_cos", "gradient_l1", "parameter", "text", "schema")}
    for a, b in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        k = f"{a}->{b}"
        c = cos(phi_full[a], phi_full[b])
        P["frc_full"][k] = c
        P["frc_subset"][k] = prior["frc"][k]
        P["frc_dir"][k] = c * norms[a] / max(norms[b], 1e-20)
        P["source_f1"][k] = indep[a]
        P["target_f1"][k] = indep[b]
        P["source_norm"][k] = norms[a]
        for n in ("gradient_cos", "gradient_l1", "parameter", "text", "schema"):
            P[n][k] = prior[n][k]

    truth_o = np.array([recovery[k] for k in OPAIRS])
    sym = {(a, b): (recovery[f"{a}->{b}"] + recovery[f"{b}->{a}"]) / 2 for a, b in UPAIRS}
    truth_u = np.array([sym[(a, b)] for a, b in UPAIRS])

    res = {"ordered": {}, "unordered_symmetrized": {}}
    for n, vals in P.items():
        xo = [vals[k] for k in OPAIRS]
        xu = [vals[f"{a}->{b}"] for a, b in UPAIRS]
        so, po = corr(xo, truth_o)
        su, pu = corr(xu, truth_u)
        res["ordered"][n] = {"spearman": so, "pearson": po}
        res["unordered_symmetrized"][n] = {"spearman": su, "pearson": pu}
    res["source_f1_by_scene"] = indep
    res["signature_norm_by_scene"] = norms
    res["recovery"] = recovery
    res["elapsed_seconds"] = time.perf_counter() - t0
    (out / "robustness.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # markdown
    L = ["# FRC 负面结果的 robustness 复核：全模块 FRC + 有向/源级预测\n",
         f"复用残差共享 recovery 真值（无新训练）。GPU1。耗时 {res['elapsed_seconds']:.0f}s。\n",
         "## 新增预测变量\n",
         "- frc_full：全 32 模块 AD-JVP 函数签名 cosine（vs 之前 3 层 6 模块子集）。",
         "- source_f1 / target_f1：源/目标独立 F1（有向，源能力假设）。",
         "- source_norm：源全签名 L2 范数。frc_dir：cos×||源||/||目标||（有向）。\n",
         "## 源级观察\n",
         "| 场景 | 独立F1 | 签名范数 | 作为父的平均 recovery |",
         "|---|---|---|---|"]
    for a in SCENES:
        avg = np.mean([recovery[f"{a}->{b}"] for b in SCENES if b != a])
        L.append(f"| {a} | {indep[a]:.4f} | {norms[a]:.1f} | {avg:.4f} |")
    L.append("\n## 相关性（Spearman）\n")
    L.append("| 预测变量 | 有序 12 对 | 无序对称 6 对 |")
    L.append("|---|---|---|")
    for n in P:
        L.append(f"| {n} | {res['ordered'][n]['spearman']:+.4f} | {res['unordered_symmetrized'][n]['spearman']:+.4f} |")
    L.append("\n## 判读\n")
    frc_full_u = res["unordered_symmetrized"]["frc_full"]["spearman"]
    grad_u = res["unordered_symmetrized"]["gradient_cos"]["spearman"]
    src_u = res["unordered_symmetrized"]["source_f1"]["spearman"]
    L.append(f"- 全模块 FRC（无序）ρ={frc_full_u:+.3f}；梯度（无序）ρ={grad_u:+.3f}；源F1（无序）ρ={src_u:+.3f}。")
    if frc_full_u < grad_u:
        L.append("- **负面结果 robust**：即使全模块 FRC 仍不优于梯度相似度。")
    else:
        L.append("- 全模块 FRC 超过梯度，子集低估了 FRC；需进一步验证。")
    L.append(f"- 源F1 与 recovery 的相关（有序 {res['ordered']['source_f1']['spearman']:+.3f}）检验'共享收益由源能力主导'假设。")
    L.append("\n局限：仍 4 场景/6 无序对，样本小；NER disjoint-schema 设定；非数学/常识语境。")
    (out / "ROBUSTNESS.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"ordered_spearman": {n: round(v["spearman"], 3) for n, v in res["ordered"].items()},
                      "unordered_spearman": {n: round(v["spearman"], 3) for n, v in res["unordered_symmetrized"].items()},
                      "elapsed_s": res["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()