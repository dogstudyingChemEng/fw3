#!/usr/bin/env python3
"""IE amortization validation on Few-NERD overlapping-schema sub-scenes.

Constructs 4 sub-scenes sharing core {person, organization, location} plus one
specific type each (building/art/product/event) -> schema Jaccard 0.6 overlap.
Tests whether the SCFC shared-dictionary mechanism (validated on math) also saves
bytes + maintains span-F1 on IE with similar (overlapping) schemas.

Generative span extraction (project span_prompt/span_metrics). Shared dictionary
from source sub-scenes' SVD atoms + per-scene coefficients + rank2 residual.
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

spec = importlib.util.spec_from_file_location("mh", ROOT / "scripts/math_frc_experiment.py")
mh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mh)

from scfc_lora.span_data import SpanExample, SpanEntity, gold_entities
from scfc_lora.span_prompt import build_span_prompt, parse_span_json
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.generative_span import build_span_features
from scfc_lora.generative import SampleTooLong
from scfc_select_v2.evaluate import install_deltas

CORE = {"person", "organization", "location"}
SPECS = ["building", "art", "product", "event"]
NORM = ROOT / "data_repaired/normalized/fewnerd"


def build_subscenes(n_train, n_test):
    train_rows = [json.loads(l) for l in open(NORM / "train.jsonl") if l.strip()]
    val_rows = [json.loads(l) for l in open(NORM / "val.jsonl") if l.strip()]
    scenes = {}
    for sp in SPECS:
        types = CORE | {sp}
        def filt(rows, n):
            out = []
            for r in rows:
                ents = [e for e in r.get("entities", []) if e["type"] in types]
                if not ents:
                    continue
                se = tuple(SpanEntity(text=e["text"], type=e["type"], start_token=int(e["start_token"]),
                                      end_token=int(e["end_token"])) for e in ents)
                out.append(SpanExample(example_id=str(r.get("id", len(out))), tokens=tuple(r["tokens"]),
                                       text=r["text"], entities=se, scene_id=sp))
                if len(out) >= n:
                    break
            return out
        scenes[sp] = {"train": filt(train_rows, n_train), "test": filt(val_rows, n_test), "types": sorted(types)}
    return scenes


def make_ie_features(examples, tokenizer, max_length):
    feats = []
    for ex in examples:
        try:
            feats.append(build_span_features(ex, tokenizer, max_length))
        except SampleTooLong:
            continue
    return feats


@torch.no_grad()
def ie_f1(composed, examples, schema_types, max_new_tokens=160, batch=16):
    tok = composed.tokenizer
    composed.model.eval()
    old = tok.padding_side
    tok.padding_side = "left"
    rows = []
    try:
        for i in range(0, len(examples), batch):
            chunk = examples[i:i + batch]
            enc = tok([build_span_prompt(ex.text) for ex in chunk], add_special_tokens=False,
                      padding=True, truncation=True, max_length=384, return_tensors="pt").to(composed.device)
            gen = composed.model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                          pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            pw = enc["input_ids"].shape[1]
            for j, ex in enumerate(chunk):
                raw = tok.decode(gen[j, pw:], skip_special_tokens=True)
                try:
                    parsed = parse_span_json(raw); syn = struct = True
                except ValueError:
                    parsed = []; syn = struct = False
                rows.append({"gold_entities": gold_entities(ex), "parsed_prediction": parsed,
                             "token_count": len(ex.tokens), "text": ex.text,
                             "json_syntax_valid": syn, "json_structure_valid": struct, "raw_generation": raw})
    finally:
        tok.padding_side = old
    m = compute_span_metrics(rows, schema_types)
    return float(m.get("entity_set", {}).get("f1", 0.0)), float(m.get("span_multiset", {}).get("f1", 0.0))


def ie_eval_delta(composed, examples, delta, schema_types):
    install_deltas(composed, "__eval__", delta)
    try:
        return ie_f1(composed, examples, schema_types)
    finally:
        composed.remove_slot("__eval__")


def svd_atoms(delta, rank):
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    keep = min(rank, int((s > 1e-8).sum().item()))
    return [(u[:, i].contiguous(), vh[i, :].contiguous()) for i in range(keep)]


def build_dictionary(deltas, sources, rank, modules):
    D, atoms = {}, {}
    for m in modules:
        cols, ats = [], []
        for s in sources:
            for (u, v) in svd_atoms(deltas[s][m], rank):
                cols.append(torch.outer(u, v).reshape(-1)); ats.append((u, v))
        D[m] = torch.stack(cols, dim=1).numpy().astype(np.float64)
        atoms[m] = ats
    return D, atoms


def fit_coefficients(D, delta, modules):
    rec, coeffs = {}, {}
    for m in modules:
        target = delta[m].float().reshape(-1).numpy().astype(np.float64)
        Dm = D[m]; gram = Dm.T @ Dm + 1e-8 * np.eye(Dm.shape[1])
        c = np.linalg.solve(gram, Dm.T @ target)
        coeffs[m] = c
        rec[m] = torch.from_numpy((Dm @ c).reshape(delta[m].shape)).float()
    return rec, coeffs


def lora_bytes(rank, modules, shape_ref, n_tasks):
    per = sum(rank * (shape_ref[m].shape[0] + shape_ref[m].shape[1]) for m in modules)
    return per * n_tasks * 2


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

    scenes = build_subscenes(args.n_train, args.n_test)
    for sp in SPECS:
        print(json.dumps({"event": "subscene", "name": sp, "types": scenes[sp]["types"],
                          "n_train": len(scenes[sp]["train"]), "n_test": len(scenes[sp]["test"])}), flush=True)
    composed = mh.build_composed()
    tok = composed.tokenizer

    feats, deltas, solo_f1 = {}, {}, {}
    for sp in SPECS:
        feats[sp] = make_ie_features(scenes[sp]["train"], tok, args.max_length)
        mh.train_slot(composed, feats[sp], "solo", args.solo_steps, args.batch, args.lr, args.solo_rank)
        d = mh.extract_delta(composed, "solo"); composed.remove_slot("solo")
        torch.save(d, out / f"delta_{sp}.pt")
        deltas[sp] = d
        ef, sf = ie_eval_delta(composed, scenes[sp]["test"], d, scenes[sp]["types"])
        solo_f1[sp] = {"entity_f1": ef, "span_f1": sf}
        print(json.dumps({"event": "solo", "scene": sp, "entity_f1": ef, "span_f1": sf,
                          "n_feats": len(feats[sp])}), flush=True)

    modules = sorted(deltas[SPECS[0]].keys())
    independent_bytes = lora_bytes(args.solo_rank, modules, deltas[SPECS[0]], len(SPECS))
    source_sets = {1: [SPECS[0]], 2: SPECS[:2], 3: SPECS[:3]}
    results = {}
    for k, sources in source_sets.items():
        D, atoms = build_dictionary(deltas, sources, args.solo_rank, modules)
        n_atoms = len(atoms[modules[0]])
        dict_bytes = sum(n_atoms * (deltas[SPECS[0]][m].shape[0] + deltas[SPECS[0]][m].shape[1]) for m in modules) * 2
        residual_bytes = lora_bytes(args.res_rank, modules, deltas[SPECS[0]], len(SPECS))
        coeff_bytes = len(SPECS) * n_atoms * len(modules) * 4
        scfc_bytes = dict_bytes + residual_bytes + coeff_bytes
        recovery = {}
        for sp in SPECS:
            rec, coeffs = fit_coefficients(D, deltas[sp], modules)
            install_deltas(composed, "parent", rec)
            mh.train_slot(composed, feats[sp], "residual", args.res_steps, args.batch, args.lr, args.res_rank)
            res = mh.extract_delta(composed, "residual")
            composed.remove_slot("residual"); composed.remove_slot("parent")
            combined = {m: rec[m] + res[m] for m in modules}
            ef, sf = ie_eval_delta(composed, scenes[sp]["test"], combined, scenes[sp]["types"])
            recovery[sp] = {"entity_f1": ef, "span_f1": sf,
                            "entity_recovery": ef / solo_f1[sp]["entity_f1"] if solo_f1[sp]["entity_f1"] > 1e-9 else 0.0}
            print(json.dumps({"event": "share", "k": k, "scene": sp, "entity_f1": ef,
                              "entity_recovery": recovery[sp]["entity_recovery"]}), flush=True)
        results[k] = {"sources": sources, "n_atoms_per_module": n_atoms,
                      "mean_entity_recovery": float(np.mean([r["entity_recovery"] for r in recovery.values()])),
                      "min_entity_recovery": float(np.min([r["entity_recovery"] for r in recovery.values()])),
                      "per_scene": recovery, "independent_bytes": independent_bytes, "scfc_bytes": scfc_bytes,
                      "byte_savings_pct": float(100 * (1 - scfc_bytes / independent_bytes))}
    results["solo_f1"] = solo_f1
    results["elapsed_seconds"] = time.perf_counter() - t0
    (out / "ie_amortization.json").write_text(json.dumps(results, indent=2))

    L = ["# Few-NERD 相似 schema IE 摊销验证\n",
         f"4 子场景共享核心 {{person,organization,location}} + 各一特定类型 (building/art/product/event)，schema Jaccard 0.6。生成式 span 抽取，entity-set F1。耗时 {results['elapsed_seconds']:.0f}s。\n",
         "## 独立基线 span F1\n| 子场景 | entity F1 | span F1 |\n|---|---|---|"]
    for sp in SPECS:
        L.append(f"| {sp} | {solo_f1[sp]['entity_f1']:.4f} | {solo_f1[sp]['span_f1']:.4f} |")
    L.append(f"\n独立 LoRA 总字节（4 场景 rank{args.solo_rank}）：{independent_bytes:,}\n")
    L.append("## 共享字典摊销 Pareto\n| k源 | 平均entity recovery | 最低 | SCFC字节 | 省字节% |\n|---|---|---|---|---|")
    for k in source_sets:
        r = results[k]
        L.append(f"| {k} | {r['mean_entity_recovery']:.4f} | {r['min_entity_recovery']:.4f} | {r['scfc_bytes']:,} | {r['byte_savings_pct']:.1f}% |")
    L.append("\n## 每场景 recovery（k=3）\n| 子场景 | entity F1 | recovery |\n|---|---|---|")
    for sp in SPECS:
        r = results[3]["per_scene"][sp]
        L.append(f"| {sp} | {r['entity_f1']:.4f} | {r['entity_recovery']:.4f} |")
    L.append("\n## 判读\n")
    r3 = results[3]
    if r3["mean_entity_recovery"] > 0.9 and r3["byte_savings_pct"] > 10:
        L.append(f"- **IE 机制成立**：相似 schema 子场景共享字典+残差平均 recovery {r3['mean_entity_recovery']:.3f}，省字节 {r3['byte_savings_pct']:.1f}%。SCFC 在重叠 schema IE 上既保 F1 又省参数。")
    elif r3["byte_savings_pct"] > 10:
        L.append(f"- 省字节 {r3['byte_savings_pct']:.1f}% 但 recovery {r3['mean_entity_recovery']:.3f}；IE 精度-成本权衡需调。")
    else:
        L.append(f"- IE 摊销省字节仅 {r3['byte_savings_pct']:.1f}%，recovery {r3['mean_entity_recovery']:.3f}；机制在 IE 优势有限。")
    L.append("\n局限：4 子场景（核心重叠 0.6）；参数空间投影；单 seed；max_length 384 截断长句；残差 rank2/150。")
    (out / "IE_AMORTIZATION_REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({k: {"mean_recovery": round(results[k]["mean_entity_recovery"], 4),
                          "byte_savings_pct": round(results[k]["byte_savings_pct"], 1)} for k in source_sets}, indent=2))


if __name__ == "__main__":
    main()