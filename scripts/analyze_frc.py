#!/usr/bin/env python3
"""Correlate compatibility predictors with sharing-benefit ground truth.

Reads predictors.json (FRC / gradient / parameter / text / schema) and the
residual-sharing recovery ground truth; reports Spearman/Pearson per predictor,
bootstrap CI for FRC-minus-gradient, and writes a markdown report. Also contrasts
the schema-bound zero-shot retention if available.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

SCENES = ["conll2003", "scierc", "wnut17", "fewnerd"]
PAIRS = [f"{a}->{b}" for a in SCENES for b in SCENES if a != b]


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan")
    return float(spearmanr(x, y).correlation), float(pearsonr(x, y).statistic)


def boot_diff(pa, pb, truth, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = len(truth)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, m, m)
        ra, _ = corr(np.asarray(pa)[idx], np.asarray(truth)[idx])
        rb, _ = corr(np.asarray(pb)[idx], np.asarray(truth)[idx])
        if np.isfinite(ra) and np.isfinite(rb):
            diffs.append(ra - rb)
    d = np.asarray(diffs)
    return {"mean": float(d.mean()), "ci_low": float(np.percentile(d, 2.5)),
            "ci_high": float(np.percentile(d, 97.5)), "p_gt0": float((d > 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path, help="dir with predictors.json")
    ap.add_argument("--residual", required=True, type=Path, help="residual_ground_truth.json")
    ap.add_argument("--zeroshot", type=Path, default=None, help="zero-shot ground_truth.json")
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()

    pred = json.loads((args.run_dir / "predictors.json").read_text())
    res = json.loads(args.residual.read_text())
    recovery = res["recovery"]
    truth = np.array([recovery[k] for k in PAIRS])

    rows = {}
    for name, vals in pred.items():
        if not vals:
            continue
        x = [vals[k] for k in PAIRS]
        sp, pe = corr(x, truth)
        rows[name] = {"spearman": sp, "pearson": pe, "values": {k: vals[k] for k in PAIRS}}

    comparisons = {}
    if "frc" in rows and "gradient_cos" in rows:
        comparisons["frc_minus_gradient_cos"] = boot_diff(
            [pred["frc"][k] for k in PAIRS], [pred["gradient_cos"][k] for k in PAIRS], truth)
    if "frc" in rows and "parameter" in rows:
        comparisons["frc_minus_parameter"] = boot_diff(
            [pred["frc"][k] for k in PAIRS], [pred["parameter"][k] for k in PAIRS], truth)
    if "frc" in rows and "text" in rows:
        comparisons["frc_minus_text"] = boot_diff(
            [pred["frc"][k] for k in PAIRS], [pred["text"][k] for k in PAIRS], truth)

    zs = None
    if args.zeroshot and args.zeroshot.exists():
        z = json.loads(args.zeroshot.read_text())
        zs_ret = z.get("retention", {})
        zs_rows = {}
        for name, vals in pred.items():
            if not vals:
                continue
            sp, pe = corr([vals[k] for k in PAIRS], [zs_ret.get(k, 0.0) for k in PAIRS])
            zs_rows[name] = {"spearman": sp, "pearson": pe}
        zs = {"retention": zs_ret, "predictor_correlations": zs_rows}

    result = {"n_pairs": len(PAIRS), "ground_truth": "residual_recovery",
              "recovery": recovery, "recovery_mean": float(truth.mean()),
              "recovery_std": float(truth.std()),
              "residual_config": res.get("config"), "independent_f1": res["independent_f1"],
              "solo_residual_f1": res.get("solo_residual_f1"),
              "predictors": rows, "comparisons": comparisons, "zeroshot_contrast": zs}
    args.report.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # markdown report
    L = []
    L.append("# 功能响应兼容性 vs 梯度相似度：受控实验结果\n")
    L.append(f"日期：2026-11-16。基座 LLaMA-3.2-1B（判别式生成 span 抽取），4 场景 "
             f"(conll2003/scierc/wnut17/fewnerd)，隔离 dev 划分，BF16，dev subset={res.get('config',{}).get('dev_subset')}。\n")
    L.append("## 设计\n")
    L.append("- **预测变量**（成对，12 有序对）：FRC（AD-JVP 函数签名 cosine，层 0/7/15 的 q/v）、"
             "gradient_cos / gradient_l1（冻结基座上场景损失对 q/v 权重梯度的 cosine/L1，TreeLoRA 信号）、"
             "parameter（适配器权重 delta cosine）、text（冻结基座文本原型 cosine）、schema（实体类型 Jaccard）。\n")
    L.append("- **真值（schema-robust）**：冻结父适配器 a，在场景 b 上训练**固定预算** rank-"
             f"{res.get('config',{}).get('res_rank')} 残差（{res.get('config',{}).get('steps')} 步、batch "
             f"{res.get('config',{}).get('batch')}、lr {res.get('config',{}).get('lr')}、{res.get('config',{}).get('n_examples')} 样本），"
             "recovery(a→b)=F1_b(父a+残差)/F1_b(独立)。残差吸收 schema 差异，故连续且不受零样本迁移的 0 地板限制。\n")
    L.append("- 零样本跨场景迁移因 schema 不相交几乎全 0（见对照），不能作共享收益真值。\n")
    L.append("## 独立基线 F1\n")
    for s in SCENES:
        L.append(f"- {s}: 独立 {res['independent_f1'][s]:.4f}，仅残差(无父) {res.get('solo_residual_f1',{}).get(s,float('nan')):.4f}")
    L.append("\n## 共享收益真值 recovery(a→b)\n")
    L.append("| pair | recovery | F1(父+残差) |")
    L.append("|---|---|---|")
    for k in PAIRS:
        L.append(f"| {k} | {recovery[k]:.4f} | {res['sharing_f1'][k]:.4f} |")
    L.append(f"\nrecovery 均值 {truth.mean():.4f}，标准差 {truth.std():.4f}。\n")
    L.append("## 预测变量与真值的相关性（12 有序对）\n")
    L.append("| 预测变量 | Spearman | Pearson |")
    L.append("|---|---|---|")
    for name in ("frc", "gradient_cos", "gradient_l1", "parameter", "text", "schema"):
        if name in rows:
            L.append(f"| {name} | {rows[name]['spearman']:.4f} | {rows[name]['pearson']:.4f} |")
    L.append("\n## FRC 相对其他信号的优劣（bootstrap 5000，Spearman 差）\n")
    L.append("| 对比 | 均值差 | 95% CI | P(差>0) |")
    L.append("|---|---|---|---|")
    for name, c in comparisons.items():
        L.append(f"| {name} | {c['mean']:.4f} | [{c['ci_low']:.4f}, {c['ci_high']:.4f}] | {c['p_gt0']:.3f} |")
    if zs:
        L.append("\n## 对照：零样本迁移 retention（schema-bound，退化）\n")
        L.append("| 预测变量 | Spearman vs 零样本 retention |")
        L.append("|---|---|")
        for name, v in zs["predictor_correlations"].items():
            L.append(f"| {name} | {v['spearman']:.4f} |")
        L.append("\n零样本 retention 几乎全 0，schema 信号平凡地'预测'它；这正说明共享收益必须用残差适配度量。\n")
    L.append("\n## 判读标准与局限\n")
    L.append("- **H1 成立**需 FRC 与 recovery 的相关显著高于 gradient_cos（bootstrap CI 排除 0 且 P(差>0) 高）。\n")
    L.append("- **局限**：仅 4 场景 / 12 有序对，样本小，相关系数置信区间宽；FRC 仅用 3 层 q/v 子集；"
             "残差固定 rank/步数（未扫 rank 求 r*）；梯度用固定探针 batch（maxlen 512）在冻结基座处计算。"
             "这些是初步受控证据，非最终论文结论；需多种子、多场景、rank 扫描复核。\n")
    args.report.write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"spearman": {k: v["spearman"] for k, v in rows.items()},
                      "comparisons": comparisons, "report": str(args.report)}, indent=2))


if __name__ == "__main__":
    main()