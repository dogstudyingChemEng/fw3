#!/usr/bin/env python3
"""Lifeline test: does FRC-based parent selection beat RANDOM selection?

Responds to "The Appeal and Reality of Recycling LoRAs" (ICML 2026), which found
similarity-based LoRA selection ~ random. If FRC selection cannot beat random
expected recovery, the whole compatibility-prediction premise fails.

Reuses existing recovery + predictors (no new training). For each target task B:
  random_mean(B) = mean_A recovery(A->B)        (expected recovery of random pick)
  frc_pick(B)    = recovery(argmax_A FRC(A,B) -> B)
  param_pick(B)  = recovery(argmax_A param(A,B) -> B)
  oracle(B)      = max_A recovery(A->B)
Paired bootstrap over (B, seed) for FRC-vs-random and FRC-vs-param. Also reports
how often FRC picks the oracle parent (vs random chance 1/(N-1)).

Runs on CPU. Settings: tight (homogeneous rank8) and heterorank (mixed 4/8/16).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ["add3", "add4", "mul22", "div2", "chain", "sub3", "mixed", "reverse"]


def load_setting(predictors_dir: Path, truth_dir: Path, frc_key: str, seeds):
    """Return list of per-(seed,target) records."""
    records = []
    for s in seeds:
        P = json.loads((predictors_dir / f"seed_{s}" / "predictors.json").read_text())
        truth = json.loads((truth_dir / f"seed_{s}" / "truth.json").read_text())
        rec = truth["recovery"]
        frc = P[frc_key]
        param = P["parameter"]
        for B in TASKS:
            cands = [A for A in TASKS if A != B]
            r = {A: rec[f"{A}->{B}"] for A in cands}
            f = {A: frc[f"{A}->{B}"] for A in cands}
            p = {A: param[f"{A}->{B}"] for A in cands}
            random_mean = float(np.mean(list(r.values())))
            oracle_A = max(r, key=r.get)
            frc_A = max(f, key=f.get)
            param_A = max(p, key=p.get)
            records.append({
                "seed": s, "target": B,
                "random_mean": random_mean,
                "frc_pick": r[frc_A], "param_pick": r[param_A], "oracle": r[oracle_A],
                "frc_hit_oracle": int(frc_A == oracle_A),
                "param_hit_oracle": int(param_A == oracle_A),
                "frc_A": frc_A, "param_A": param_A, "oracle_A": oracle_A,
            })
    return records


def paired_bootstrap(diffs, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    means = np.array(means)
    return {"mean": float(d.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "p_gt0": float((means > 0).mean())}


def analyze(records, label):
    frc = np.array([r["frc_pick"] for r in records])
    par = np.array([r["param_pick"] for r in records])
    rnd = np.array([r["random_mean"] for r in records])
    ora = np.array([r["oracle"] for r in records])
    out = {
        "label": label, "n_points": len(records),
        "mean_recovery": {"FRC_select": float(frc.mean()), "param_select": float(par.mean()),
                          "random": float(rnd.mean()), "oracle": float(ora.mean())},
        "frc_minus_random": paired_bootstrap(frc - rnd),
        "frc_minus_param": paired_bootstrap(frc - par),
        "param_minus_random": paired_bootstrap(par - rnd),
        "oracle_hit_rate": {"FRC": float(np.mean([r["frc_hit_oracle"] for r in records])),
                            "param": float(np.mean([r["param_hit_oracle"] for r in records])),
                            "random_chance": 1.0 / (len(TASKS) - 1)},
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expand", required=True, type=Path, help="homogeneous predictors source")
    ap.add_argument("--tight", required=True, type=Path, help="homogeneous recovery truth source")
    ap.add_argument("--heterorank", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", default="13,42,123")
    args = ap.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    res = {}
    recs_hom = load_setting(args.expand, args.tight, "frc", seeds)
    recs_het = load_setting(args.heterorank, args.heterorank, "frc_math", seeds)
    for label, recs in [("homogeneous_rank8", recs_hom), ("heterogeneous_rank", recs_het)]:
        res[label] = analyze(recs, label)
        (out / f"records_{label}.json").write_text(json.dumps(recs, indent=2))
    # pooled
    all_recs = recs_hom + recs_het
    res["pooled"] = analyze(all_recs, "pooled")
    (out / "lifeline.json").write_text(json.dumps(res, indent=2))

    L = ["# 生死线实验：FRC 选父 vs 随机选父\n",
         "回应 Recycling LoRAs (ICML 2026)\"相似度选择≈随机\"。复用 tight/heterorank recovery，无新训练。\n",
         "对每个目标任务 B：random=mean_A recovery(A→B)；FRC/param=按相似度选父的 recovery；oracle=max。\n",
         "## 平均 recovery（越高越好）\n",
         "| 设定 | FRC选父 | 参数选父 | 随机 | Oracle |",
         "|---|---|---|---|---|"]
    for label in ["homogeneous_rank8", "heterogeneous_rank", "pooled"]:
        m = res[label]["mean_recovery"]
        L.append(f"| {label} | {m['FRC_select']:.4f} | {m['param_select']:.4f} | {m['random']:.4f} | {m['oracle']:.4f} |")
    L.append("\n## 配对 bootstrap（FRC−随机，>0 表示 FRC 优于随机）\n")
    L.append("| 设定 | 均值差 | 95% CI | P(>0) | 判定 |")
    L.append("|---|---|---|---|---|")
    for label in ["homogeneous_rank8", "heterogeneous_rank", "pooled"]:
        b = res[label]["frc_minus_random"]
        verdict = "**FRC>随机 显著**" if b["ci_low"] > 0 else ("方向支持" if b["p_gt0"] > 0.9 else "未显著")
        L.append(f"| {label} | {b['mean']:+.4f} | [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}] | {b['p_gt0']:.3f} | {verdict} |")
    L.append("\n## FRC−参数 / 参数−随机\n")
    L.append("| 设定 | FRC−参数 (P>0) | 参数−随机 (P>0) |")
    L.append("|---|---|---|")
    for label in ["homogeneous_rank8", "heterogeneous_rank", "pooled"]:
        fp = res[label]["frc_minus_param"]; pr = res[label]["param_minus_random"]
        L.append(f"| {label} | {fp['mean']:+.4f} ({fp['p_gt0']:.3f}) | {pr['mean']:+.4f} ({pr['p_gt0']:.3f}) |")
    L.append("\n## Oracle 命中率（FRC 选中 recovery 最高父的比例）\n")
    L.append("| 设定 | FRC | 参数 | 随机概率 |")
    L.append("|---|---|---|---|")
    for label in ["homogeneous_rank8", "heterogeneous_rank", "pooled"]:
        h = res[label]["oracle_hit_rate"]
        L.append(f"| {label} | {h['FRC']:.3f} | {h['param']:.3f} | {h['random_chance']:.3f} |")
    L.append("\n## 判读\n")
    pool = res["pooled"]["frc_minus_random"]
    het = res["heterogeneous_rank"]["frc_minus_random"]
    if pool["ci_low"] > 0 or het["ci_low"] > 0:
        L.append("- **生死线通过**：FRC 选父显著优于随机（至少一个设定 CI 排除 0）。兼容性预测有用，Recycling LoRAs 质疑在本设定被反驳。")
    elif pool["p_gt0"] > 0.9 or het["p_gt0"] > 0.9:
        L.append("- **方向通过但未严格显著**：FRC 选父优于随机概率>90%，CI 含 0。需更多种子/任务。")
    else:
        L.append("- **生死线未通过**：FRC 选父未显著优于随机。兼容性预测前提受支持不足，应转向机制性研究。")
    L.append(f"-  pooled FRC−随机 P(>0)={pool['p_gt0']:.3f}；异构 P(>0)={het['p_gt0']:.3f}。")
    L.append("\n局限：8 任务×3 种子=24 配对点/设定；合成算术；recovery 真值固定预算。")
    (out / "LIFELINE_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({k: {"mean": v["mean_recovery"],
                          "frc_random": v["frc_minus_random"],
                          "oracle_hit": v["oracle_hit_rate"]} for k, v in res.items()}, indent=2))


if __name__ == "__main__":
    main()