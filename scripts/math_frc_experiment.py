#!/usr/bin/env python3
"""Math multi-task test of FRC vs gradient similarity (the claim's original context).

Real math benchmarks are unavailable (HF blocked), so we generate synthetic
arithmetic tasks locally. This lets us construct the exact divergence case:
add2 vs add3 are the SAME algorithm at different scale (high functional
similarity) but may have different gradients. Short numeric answers make
generative accuracy evaluation fast.

Tasks: add2, add3, sub2, mul2, chain (2-step). 5 scenes -> 20 ordered / 10 unordered pairs.

Pipeline (reuses ComposedLM + AD-JVP signature bank from the project):
  solo   : train a LoRA adapter per task, measure exact-match accuracy.
  pred   : FRC (full-module JVP signature cosine), gradient cosine/L1 (base q/v
           loss grad), parameter delta cosine, source accuracy.
  truth  : freeze parent A, train fixed-budget rank-4 residual on B, recovery =
           acc_B(parent+residual) / acc_B(solo).
  analyze: Spearman ordered/unordered + partial correlation controlling source acc.

Safety: physical GPU1 only; writes only to the output dir.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL = "/home/kanghouyu/models/Llama-3.2-1B"
TASKS = ["add3", "add4", "mul22", "sub3", "chain"]


def stable_task_seed(task, mod=10000):
    digest = hashlib.sha256(task.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % mod
OPAIRS = [f"{a}->{b}" for a in TASKS for b in TASKS if a != b]
UPAIRS = [(a, b) for i, a in enumerate(TASKS) for b in TASKS[i + 1:]]


# ---------------------------------------------------------------- data
def gen_task(task: str, n: int, seed: int):
    rng = random.Random(seed)
    rows = []
    seen = set()
    attempts = 0
    while len(rows) < n:
        attempts += 1
        if attempts > n * 100:
            raise ValueError(f"task {task}: insufficient unique problems (got {len(rows)}/{n})")
        if task == "add3":
            a, b = rng.randint(100, 999), rng.randint(100, 999)
            prompt, ans = f"Compute {a} + {b}.\nAnswer:", a + b
        elif task == "add4":
            a, b = rng.randint(1000, 9999), rng.randint(1000, 9999)
            prompt, ans = f"Compute {a} + {b}.\nAnswer:", a + b
        elif task == "mul22":
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            prompt, ans = f"Compute {a} * {b}.\nAnswer:", a * b
        elif task == "sub3":
            a = rng.randint(200, 999); b = rng.randint(100, a - 1)
            prompt, ans = f"Compute {a} - {b}.\nAnswer:", a - b
        elif task == "chain":
            s = rng.randint(10, 50); add = rng.randint(1, 20); sub = rng.randint(1, 20)
            prompt, ans = f"Start with {s}. Add {add}. Then subtract {sub}.\nAnswer:", s + add - sub
        elif task == "div2":
            b = rng.randint(2, 20); q = rng.randint(10, 99); a = b * q
            prompt, ans = f"Compute {a} / {b}.\nAnswer:", q
        elif task == "chain3":
            s = rng.randint(100, 999); a = rng.randint(10, 99); b = rng.randint(10, 99); c = rng.randint(10, 99)
            prompt, ans = f"Start with {s}. Add {a}. Subtract {b}. Add {c}.\nAnswer:", s + a - b + c
        elif task == "mixed":
            a = rng.randint(1, 30); b = rng.randint(2, 9); c = rng.randint(2, 9)
            prompt, ans = f"Compute {a} + {b} * {c}.\nAnswer:", a + b * c
        elif task == "reverse":
            num = rng.randint(1000, 9999)
            prompt, ans = f"Reverse the digits of {num}.\nAnswer:", int(str(num)[::-1])
        else:
            raise ValueError(task)
        key = prompt
        if key in seen:
            continue
        seen.add(key)
        rows.append({"prompt": prompt, "answer": int(ans)})
    return rows


def make_features(rows, tokenizer, max_length=64):
    feats = []
    eos = tokenizer.eos_token_id
    for r in rows:
        p_ids = tokenizer(r["prompt"], add_special_tokens=True)["input_ids"]
        if isinstance(p_ids[0], list):
            p_ids = p_ids[0]
        a_ids = tokenizer(f" {r['answer']}", add_special_tokens=False)["input_ids"] + [eos]
        ids = p_ids + a_ids
        if len(ids) > max_length:
            continue
        feats.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                      "labels": [-100] * len(p_ids) + a_ids})
    return feats


def collate(feats, pad_id):
    maxlen = max(len(f["input_ids"]) for f in feats)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in feats:
        pad = maxlen - len(f["input_ids"])
        out["input_ids"].append(f["input_ids"] + [pad_id] * pad)
        out["attention_mask"].append(f["attention_mask"] + [0] * pad)
        out["labels"].append(f["labels"] + [-100] * pad)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def first_int(text):
    m = re.search(r"-?\d+", text.replace(",", ""))
    return int(m.group()) if m else None


# ---------------------------------------------------------------- model helpers
def build_composed():
    from scfc_lora.lora_composition import ComposedLM
    return ComposedLM.from_pretrained(MODEL, device="cuda:0", torch_dtype="bfloat16", local_files_only=True)


def extract_delta(composed, slot):
    return {k: composed.modules[k].slots[slot].delta().detach().float().cpu() for k in composed.modules}


def train_slot(composed, feats, slot, steps, batch, lr, rank, alpha=16.0):
    composed.add_lora(slot, r=rank, alpha=alpha, dropout=0.05, trainable=True)
    composed.set_gate(slot, 1.0)
    params = composed.parameters_for([slot], trainable_only=True)
    opt = torch.optim.AdamW(params, lr=lr)
    composed.model.train()
    pad = composed.tokenizer.pad_token_id
    losses = []
    for step in range(steps):
        rows = [feats[(step * batch + i) % len(feats)] for i in range(batch)]
        b = {k: v.to(composed.device) for k, v in collate(rows, pad).items()}
        opt.zero_grad(set_to_none=True)
        loss = composed.model(**b).loss
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
    composed.model.eval()
    return losses


@torch.no_grad()
def accuracy(composed, rows, batch=32, max_new_tokens=12):
    tok = composed.tokenizer
    composed.model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    correct = 0
    try:
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            enc = tok([r["prompt"] for r in chunk], add_special_tokens=True, padding=True,
                      truncation=True, max_length=64, return_tensors="pt").to(composed.device)
            gen = composed.model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                          pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            pw = enc["input_ids"].shape[1]
            for j, r in enumerate(chunk):
                text = tok.decode(gen[j, pw:], skip_special_tokens=True)
                if first_int(text) == r["answer"]:
                    correct += 1
    finally:
        tok.padding_side = old_side
    return correct / len(rows)


def eval_delta(composed, rows, delta):
    from scfc_select_v2.evaluate import install_deltas
    install_deltas(composed, "__eval__", delta)
    try:
        return accuracy(composed, rows)
    finally:
        composed.remove_slot("__eval__")


def cosine(a, b):
    x = torch.as_tensor(a).float().reshape(-1); y = torch.as_tensor(b).float().reshape(-1)
    d = float(x.norm() * y.norm())
    return 0.0 if d <= 1e-20 else float(torch.dot(x, y) / d)


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan")
    return float(spearmanr(x, y).correlation), float(pearsonr(x, y).statistic)


def partial(x, y, z):
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    rxy = spearmanr(x, y).correlation; rxz = spearmanr(x, z).correlation; ryz = spearmanr(y, z).correlation
    denom = np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    return float((rxy - rxz * ryz) / denom) if denom > 1e-12 else float("nan")


# ---------------------------------------------------------------- stages
def stage_data(out):
    data = {}
    for t in TASKS:
        data[t] = {"train": gen_task(t, 1200, seed=stable_task_seed(t)),
                   "test": gen_task(t, 300, seed=stable_task_seed(t) + 1)}
    (out / "data.json").write_text(json.dumps(data), encoding="utf-8")
    print(json.dumps({"event": "data", "tasks": TASKS, "train": 1200, "test": 300}))


def stage_solo(out, steps, batch, lr, rank):
    data = json.loads((out / "data.json").read_text())
    composed = build_composed()
    tok = composed.tokenizer
    solo_acc, solo_delta = {}, {}
    for t in TASKS:
        feats = make_features(data[t]["train"], tok)
        losses = train_slot(composed, feats, "solo", steps, batch, lr, rank)
        delta = extract_delta(composed, "solo")
        composed.remove_slot("solo")
        torch.save(delta, out / f"delta_{t}.pt")
        acc = eval_delta(composed, data[t]["test"], delta)
        solo_acc[t] = acc; solo_delta[t] = delta
        print(json.dumps({"event": "solo", "task": t, "acc": acc, "final_loss": losses[-1]}), flush=True)
    (out / "solo.json").write_text(json.dumps({"accuracy": solo_acc,
                                              "config": {"steps": steps, "batch": batch, "lr": lr, "rank": rank}}), encoding="utf-8")


def stage_pred(out):
    from scfc_select_v3.jvp_signatures import JVPSignatureBank
    data = json.loads((out / "data.json").read_text())
    solo = json.loads((out / "solo.json").read_text())["accuracy"]
    composed = build_composed()
    tok = composed.tokenizer
    bank = JVPSignatureBank(composed, out / "jvp_cache")
    deltas = {t: torch.load(out / f"delta_{t}.pt", weights_only=True) for t in TASKS}
    phi, norms, grad = {}, {}, {}
    keys = [k for k in composed.modules if k.endswith(("q_proj", "v_proj"))]
    for t in TASKS:
        sig = bank.delta_signatures(deltas[t])
        phi[t] = torch.cat([sig[k].detach().float().cpu().reshape(-1) for k in sorted(sig)])
        norms[t] = float(phi[t].norm())
        # gradient at frozen base
        feats = make_features(data[t]["train"][:64], tok)[:16]
        b = {k: v.to(composed.device) for k, v in collate(feats, tok.pad_token_id).items()}
        weights = {k: composed.modules[k].base.weight for k in keys}
        saved = {k: w.requires_grad for k, w in weights.items()}
        for w in weights.values():
            w.requires_grad_(True); w.grad = None
        composed.model.eval()
        loss = composed.model(**b).loss
        loss.backward()
        grad[t] = torch.cat([weights[k].grad.detach().float().cpu().reshape(-1) for k in keys])
        for k, w in weights.items():
            w.requires_grad_(saved[k]); w.grad = None
        print(json.dumps({"event": "pred", "task": t, "sig_norm": norms[t]}), flush=True)
    P = {n: {} for n in ("frc", "frc_dir", "gradient_cos", "gradient_l1", "parameter", "source_acc", "source_norm")}
    for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        k = f"{a}->{b_}"
        c = cosine(phi[a], phi[b_])
        P["frc"][k] = c
        P["frc_dir"][k] = c * norms[a] / max(norms[b_], 1e-20)
        P["gradient_cos"][k] = cosine(grad[a], grad[b_])
        P["gradient_l1"][k] = float((grad[a] - grad[b_]).abs().mean())
        P["parameter"][k] = cosine(torch.cat([deltas[a][m].reshape(-1) for m in sorted(deltas[a])]),
                                   torch.cat([deltas[b_][m].reshape(-1) for m in sorted(deltas[b_])]))
        P["source_acc"][k] = solo[a]
        P["source_norm"][k] = norms[a]
    (out / "predictors.json").write_text(json.dumps(P, indent=2), encoding="utf-8")
    (out / "sig_norms.json").write_text(json.dumps(norms, indent=2), encoding="utf-8")


def stage_truth(out, res_rank, steps, batch, lr):
    from scfc_select_v2.evaluate import install_deltas
    data = json.loads((out / "data.json").read_text())
    solo = json.loads((out / "solo.json").read_text())["accuracy"]
    composed = build_composed()
    tok = composed.tokenizer
    deltas = {t: torch.load(out / f"delta_{t}.pt", weights_only=True) for t in TASKS}
    feats = {t: make_features(data[t]["train"], tok) for t in TASKS}
    sharing_acc, recovery = {}, {}
    for a, b_ in [(k.split("->")[0], k.split("->")[1]) for k in OPAIRS]:
        t0 = time.perf_counter()
        install_deltas(composed, "parent", deltas[a])
        losses = train_slot(composed, feats[b_], "residual", steps, batch, lr, res_rank)
        res = extract_delta(composed, "residual")
        composed.remove_slot("residual"); composed.remove_slot("parent")
        combined = {m: deltas[a][m] + res[m] for m in composed.modules}
        acc = eval_delta(composed, data[b_]["test"], combined)
        k = f"{a}->{b_}"
        sharing_acc[k] = acc
        recovery[k] = acc / solo[b_] if solo[b_] > 1e-9 else 0.0
        print(json.dumps({"event": "sharing", "pair": k, "acc": acc, "recovery": recovery[k],
                          "seconds": time.perf_counter() - t0}), flush=True)
        (out / "truth.json").write_text(json.dumps({"solo_acc": solo, "sharing_acc": sharing_acc,
                                                   "recovery": recovery,
                                                   "config": {"res_rank": res_rank, "steps": steps, "batch": batch, "lr": lr}}), encoding="utf-8")


def stage_analyze(out):
    P = json.loads((out / "predictors.json").read_text())
    truth = json.loads((out / "truth.json").read_text())
    rec = truth["recovery"]; solo = truth["solo_acc"]
    Yo = np.array([rec[k] for k in OPAIRS])
    sym = {(a, b): (rec[f"{a}->{b}"] + rec[f"{b}->{a}"]) / 2 for a, b in UPAIRS}
    Yu = np.array([sym[(a, b)] for a, b in UPAIRS])
    Z = np.array([solo[k.split("->")[0]] for k in OPAIRS])
    res = {"ordered": {}, "unordered": {}, "partial_control_source_acc": {}, "solo_acc": solo, "recovery": rec}
    for n, vals in P.items():
        xo = [vals[k] for k in OPAIRS]; xu = [vals[f"{a}->{b}"] for a, b in UPAIRS]
        res["ordered"][n] = corr(xo, Yo)[0]
        res["unordered"][n] = corr(xu, Yu)[0]
        if n not in ("source_acc", "source_norm"):
            res["partial_control_source_acc"][n] = partial(xo, Yo, Z)
    (out / "analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    L = ["# 数学多任务设定：FRC vs 梯度相似度\n",
         f"合成算术任务 {TASKS}，LLaMA-3.2-1B 生成式 QA，exact-match accuracy。GPU1。\n",
         "## solo accuracy\n", "| task | acc |", "|---|---|"]
    for t in TASKS:
        L.append(f"| {t} | {solo[t]:.4f} |")
    L.append("\n## recovery(a→b)\n| pair | recovery | acc |\n|---|---|---|")
    for k in OPAIRS:
        L.append(f"| {k} | {rec[k]:.4f} | {truth['sharing_acc'][k]:.4f} |")
    L.append("\n## Spearman 相关\n| 预测变量 | 有序20对 | 无序10对 | 偏相关(控制源acc) |\n|---|---|---|---|")
    for n in P:
        pc = res["partial_control_source_acc"].get(n, float("nan"))
        L.append(f"| {n} | {res['ordered'][n]:+.4f} | {res['unordered'][n]:+.4f} | {pc:+.4f} |")
    L.append("\n## 判读\n")
    fo = res["ordered"]["frc"]; go = res["ordered"]["gradient_cos"]
    fu = res["unordered"]["frc"]; gu = res["unordered"]["gradient_cos"]
    L.append(f"- FRC 有序 {fo:+.3f} / 无序 {fu:+.3f}；梯度 有序 {go:+.3f} / 无序 {gu:+.3f}。")
    fp = res["partial_control_source_acc"].get("frc", float("nan"))
    gp = res["partial_control_source_acc"].get("gradient_cos", float("nan"))
    L.append(f"- 控制源 accuracy 后偏相关：FRC {fp:+.3f}，梯度 {gp:+.3f}。")
    if fu > gu and fu > 0.3:
        L.append("- 在数学设定下 FRC（无序）超过梯度，主张获得支持（需看偏相关与样本量）。")
    elif abs(fu) < 0.2 and abs(gu) < 0.2:
        L.append("- 数学设定下 FRC 与梯度均弱；成对兼容性效应仍不显著。")
    else:
        L.append(f"- 数学设定下未见 FRC 稳健优于梯度（FRC无序{fu:+.3f} vs 梯度{gu:+.3f}）。")
    L.append("\n局限：合成算术（非真实 GSM8K）；5 任务/10 无序对；残差固定预算；单种子。")
    (out / "MATH_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"ordered": {k: round(v, 3) for k, v in res["ordered"].items()},
                      "unordered": {k: round(v, 3) for k, v in res["unordered"].items()},
                      "partial": {k: round(v, 3) for k, v in res["partial_control_source_acc"].items()}}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--stage", default="all", choices=["data", "solo", "pred", "truth", "analyze", "all"])
    ap.add_argument("--solo-steps", type=int, default=300)
    ap.add_argument("--solo-rank", type=int, default=8)
    ap.add_argument("--res-rank", type=int, default=4)
    ap.add_argument("--res-steps", type=int, default=250)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    st = args.stage
    if st in ("data", "all"):
        stage_data(out)
    if st in ("solo", "all"):
        stage_solo(out, args.solo_steps, args.batch, args.lr, args.solo_rank)
    if st in ("pred", "all"):
        stage_pred(out)
    if st in ("truth", "all"):
        stage_truth(out, args.res_rank, args.res_steps, args.batch, args.lr)
    if st in ("analyze", "all"):
        stage_analyze(out)


if __name__ == "__main__":
    main()