#!/usr/bin/env python3
"""Cost-accuracy tradeoff: cheap-probe FRC vs full-adapter parameter cosine.

FRC's claimed unique value is predicting sharing WITHOUT fully training the
target adapter. This trains cheap probes (30 / 100 steps) and computes both FRC
(math probes) and parameter cosine from them, comparing against the full-adapter
(300-step) versions already computed. Ground truth = tight-budget (rank2/100)
recovery, reused. Shows how each predictor degrades as training cost drops.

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
UPAIRS = [(a, b) for i, a in enumerate(TASKS) for b in TASKS[i + 1:]]
MATH_CAL = ROOT / "specs/calibration_math.jsonl"
CHEAP_K = [30, 100]


def train_snapshots(composed, feats, steps_list, batch, lr, rank):
    tok = composed.tokenizer
    composed.add_lora("probe", r=rank, alpha=16.0, dropout=0.05, trainable=True)
    composed.set_gate("probe", 1.0)
    params = composed.parameters_for(["probe"], trainable_only=True)
    opt = torch.optim.AdamW(params, lr=lr)
    composed.model.train()
    snaps = {}
    maxk = max(steps_list)
    for step in range(1, maxk + 1):
        rows = [feats[(step * batch + i) % len(feats)] for i in range(batch)]
        b = {k: v.to(composed.device) for k, v in mh.collate(rows, tok.pad_token_id).items()}
        opt.zero_grad(set_to_none=True)
        composed.model(**b).loss.backward()
        opt.step()
        if step in steps_list:
            snaps[step] = mh.extract_delta(composed, "probe")
    composed.remove_slot("probe")
    composed.model.eval()
    return snaps


def flat(d):
    return torch.cat([d[m].reshape(-1) for m in sorted(d)])


def run_seed(exp_seed, tp_seed, tight_seed, out, seed, batch, lr, rank):
    sd = out / f"seed_{seed}"; sd.mkdir(parents=True, exist_ok=True)
    data = json.loads((exp_seed / "data.json").read_text())
    full_deltas = {t: torch.load(exp_seed / f"delta_{t}.pt", weights_only=True) for t in TASKS}
    frc_full = json.loads((tp_seed / "predictors.json").read_text())["frc_math"]
    recovery = json.loads((tight_seed / "truth.json").read_text())["recovery"]
    solo_acc = json.loads((tight_seed / "truth.json").read_text())["solo_acc"]

    composed = mh.build_composed()
    tok = composed.tokenizer
    from scfc_select_v3.jvp_signatures import JVPSignatureBank
    bank = JVPSignatureBank(composed, sd / "jvp_cache_cost", calibration_path=str(MATH_CAL))

    torch.manual_seed(seed)
    snaps = {}
    for t in TASKS:
        feats = mh.make_features(data[t]["train"], tok)
        snaps[t] = train_snapshots(composed, feats, CHEAP_K, batch, lr, rank)
        print(json.dumps({"event": "probe_trained", "seed": seed, "task": t}), flush=True)

    # parameter cosine at each K (cheap snapshots + full)
    param = {K: {} for K in CHEAP_K + [300]}
    frc = {K: {} for K in CHEAP_K + [300]}
    for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        k = f"{a}->{b_}"
        for K in CHEAP_K:
            param[K][k] = mh.cosine(flat(snaps[a][K]), flat(snaps[b_][K]))
        param[300][k] = mh.cosine(flat(full_deltas[a]), flat(full_deltas[b_]))
        frc[300][k] = frc_full[k]
    # FRC at cheap K
    for K in CHEAP_K:
        phi = {}
        for t in TASKS:
            sig = bank.delta_signatures(snaps[t][K])
            phi[t] = torch.cat([sig[m].detach().float().cpu().reshape(-1) for m in sorted(sig)])
        for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
            frc[K][f"{a}->{b_}"] = mh.cosine(phi[a], phi[b_])
        print(json.dumps({"event": "frc_cheap", "seed": seed, "K": K}), flush=True)

    Yo = np.array([recovery[k] for k in OPAIRS])
    sym = {(a, b): (recovery[f"{a}->{b}"] + recovery[f"{b}->{a}"]) / 2 for a, b in UPAIRS}
    Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
    Z = np.array([solo_acc[k.split("->")[0]] for k in OPAIRS])
    ana = {"seed": seed, "frc": {}, "param": {}}
    for K in CHEAP_K + [300]:
        ana["frc"][K] = {"ordered": mh.corr([frc[K][k] for k in OPAIRS], Yo)[0],
                         "unordered": mh.corr([frc[K][f"{a}->{b}"] for a, b in UPAIRS], Yu)[0],
                         "partial": mh.partial([frc[K][k] for k in OPAIRS], Yo, Z)}
        ana["param"][K] = {"ordered": mh.corr([param[K][k] for k in OPAIRS], Yo)[0],
                           "unordered": mh.corr([param[K][f"{a}->{b}"] for a, b in UPAIRS], Yu)[0],
                           "partial": mh.partial([param[K][k] for k in OPAIRS], Yo, Z)}
    (sd / "analysis.json").write_text(json.dumps(ana, indent=2))
    (sd / "predictors.json").write_text(json.dumps({"frc": {str(K): frc[K] for K in frc},
                                                    "param": {str(K): param[K] for K in param}}, indent=2))
    print(json.dumps({"event": "seed_analysis", "seed": seed,
                      "frc_unordered": {K: round(ana["frc"][K]["unordered"], 3) for K in ana["frc"]},
                      "param_unordered": {K: round(ana["param"][K]["unordered"], 3) for K in ana["param"]}}), flush=True)
    return ana, frc, param, sym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-source", required=True, type=Path)
    ap.add_argument("--taskprobe-source", required=True, type=Path)
    ap.add_argument("--tight-source", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seeds", default="13,42,123")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.perf_counter()
    all_ana, all_frc, all_param, all_sym = [], [], [], []
    for s in seeds:
        ana, frc, param, sym = run_seed(args.exp_source / f"seed_{s}", args.taskprobe_source / f"seed_{s}",
                                        args.tight_source / f"seed_{s}", out, s, args.batch, args.lr, args.rank)
        all_ana.append(ana); all_frc.append(frc); all_param.append(param); all_sym.append(sym)

    Ks = CHEAP_K + [300]
    agg = {"seeds": seeds, "cost_steps": Ks, "frc_unordered_mean": {}, "param_unordered_mean": {},
           "frc_partial_mean": {}, "param_partial_mean": {}}
    for K in Ks:
        agg["frc_unordered_mean"][K] = float(np.mean([a["frc"][K]["unordered"] for a in all_ana]))
        agg["param_unordered_mean"][K] = float(np.mean([a["param"][K]["unordered"] for a in all_ana]))
        agg["frc_partial_mean"][K] = float(np.mean([a["frc"][K]["partial"] for a in all_ana]))
        agg["param_partial_mean"][K] = float(np.mean([a["param"][K]["partial"] for a in all_ana]))

    def boot_at(K):
        rng = np.random.default_rng(0); diffs = []
        for _ in range(5000):
            ds = []
            for frc, param, sym in zip(all_frc, all_param, all_sym):
                Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
                idx = rng.integers(0, len(Yu), len(Yu))
                xf = np.array([frc[K][f"{a}->{b}"] for a, b in UPAIRS])[idx]
                xp = np.array([param[K][f"{a}->{b}"] for a, b in UPAIRS])[idx]
                rf = spearmanr(xf, Yu[idx]).correlation; rp = spearmanr(xp, Yu[idx]).correlation
                if np.isfinite(rf) and np.isfinite(rp):
                    ds.append(rf - rp)
            if ds:
                diffs.append(np.mean(ds))
        d = np.array(diffs)
        return {"mean": float(d.mean()), "ci_low": float(np.percentile(d, 2.5)),
                "ci_high": float(np.percentile(d, 97.5)), "p_gt0": float((d > 0).mean())}
    agg["bootstrap_frc_minus_param_by_K"] = {str(K): boot_at(K) for K in Ks}
    agg["elapsed_seconds"] = time.perf_counter() - t0
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2))

    L = ["# 成本-精度对照：廉价探针 FRC vs 参数 cosine\n",
         f"探针训练步数 K ∈ {Ks}（300=完整）。FRC 用数学探针；真值=紧预算 recovery。种子 {seeds}。耗时 {agg['elapsed_seconds']:.0f}s。\n",
         "## 无序 Spearman 随训练成本变化\n",
         "| K(步) | FRC | 参数cosine | FRC−参数 | FRC偏相关 | 参数偏相关 |",
         "|---|---|---|---|---|---|"]
    for K in Ks:
        b = agg["bootstrap_frc_minus_param_by_K"][str(K)]
        L.append(f"| {K} | {agg['frc_unordered_mean'][K]:+.3f} | {agg['param_unordered_mean'][K]:+.3f} | {b['mean']:+.3f} (P>0={b['p_gt0']:.2f}) | {agg['frc_partial_mean'][K]:+.3f} | {agg['param_partial_mean'][K]:+.3f} |")
    L.append("\n## 判读\n")
    f30 = agg["frc_unordered_mean"][30]; p30 = agg["param_unordered_mean"][30]
    f300 = agg["frc_unordered_mean"][300]; p300 = agg["param_unordered_mean"][300]
    L.append(f"- 完整(300步)：FRC {f300:+.3f}，参数 {p300:+.3f}。")
    L.append(f"- 廉价(30步, 1/10成本)：FRC {f30:+.3f}，参数 {p30:+.3f}。")
    L.append(f"- FRC 从300→30步保留 {f30/f300*100:.0f}% 精度；参数保留 {p30/p300*100:.0f}%。")
    b30 = agg["bootstrap_frc_minus_param_by_K"]["30"]
    if f30 > p30 and b30["p_gt0"] > 0.8:
        L.append(f"- **低成本下 FRC 优于参数 cosine**（30步 FRC−参数 P>0={b30['p_gt0']:.2f}）：FRC 的成本-精度权衡更优。")
    elif abs(f30 - p30) < 0.05:
        L.append("- 低成本下 FRC 与参数 cosine 接近；FRC 免完整训练的优势需结合成本论证。")
    else:
        L.append(f"- 低成本下参数 cosine({p30:+.3f}) vs FRC({f30:+.3f})；见 bootstrap。")
    L.append("\n局限：合成算术、3 种子、紧预算真值；廉价探针为完整训练的前缀快照。")
    (out / "COST_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"frc_unordered": {K: round(agg["frc_unordered_mean"][K], 3) for K in Ks},
                      "param_unordered": {K: round(agg["param_unordered_mean"][K], 3) for K in Ks},
                      "boot_frc_param_30": agg["bootstrap_frc_minus_param_by_K"]["30"],
                      "elapsed_s": agg["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()