#!/usr/bin/env python3
"""Schema-robust sharing-benefit ground truth for the FRC-vs-gradient test.

Zero-shot cross-scene transfer is schema-bound (disjoint entity-type sets give
F1~0), so it cannot measure sharing benefit. Instead we measure the SCFC-style
mechanism: freeze a parent adapter (scene a), train a FIXED-budget residual LoRA
on scene b, and evaluate F1 recovery relative to b's independent adapter.

    recovery(a->b) = F1_b(parent_a + residual_r trained on b) / F1_b(independent)

Every pair uses the identical residual rank, steps, batch, lr, example count and
length cap, so recovery is a fair, continuous, schema-robust compatibility target.

Safety: physical GPU1 only; reuses campaign adapters READ-ONLY; writes only to the
given output dir. Never touches the active campaign.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCENES = ["conll2003", "scierc", "wnut17", "fewnerd"]
MANIFEST = ROOT / "artifacts/v3_controls_preflight_20261113/splits_seed20261113/manifest.json"
CAMPAIGN = ROOT / "artifacts/v3_controls/recovery_20261115T070834Z"
ADAPTERS = json.loads((CAMPAIGN / "adapters.json").read_text(encoding="utf-8"))


def f1_of(m):
    return float(m["f1"]) if "f1" in m else float(m.get("span_multiset", {}).get("f1", 0.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--independent-json", type=Path, default=None,
                    help="ground_truth.json from the zero-shot run (reuse independent F1)")
    ap.add_argument("--dev-subset", type=int, default=512)
    ap.add_argument("--res-rank", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-examples", type=int, default=256)
    ap.add_argument("--maxlen", type=int, default=512)
    args = ap.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    from scfc_select_v3.controls_data import activate_control_splits
    activate_control_splits(MANIFEST)
    from scfc_select_v2 import paths
    from scfc_select_v2.evaluate import install_adapter_exact
    from scfc_select_v3.gpu_evaluate import GPUEvaluator
    from scfc_lora.shared_baseline import adapter_deltas
    from scfc_lora.span_data import load_span_examples
    from scfc_lora.independent_lora import build_training_features
    from scfc_lora.generative import collate_features

    evaluator = GPUEvaluator(out / "eval", device="cuda:0", dtype="bfloat16", batch_size=32)
    composed = evaluator.composed
    tokenizer = composed.tokenizer
    parent_deltas = {s: adapter_deltas(ADAPTERS[s]) for s in SCENES}

    # independent F1 (reuse or recompute)
    independent = {}
    if args.independent_json and args.independent_json.exists():
        independent = json.loads(args.independent_json.read_text())["independent_f1"]
        print(json.dumps({"event": "reuse_independent", "f1": independent}), flush=True)
    else:
        for s in SCENES:
            independent[s] = f1_of(evaluator.evaluate_adapter(
                s, ADAPTERS[s], split="dev", subset=True, subset_size=args.dev_subset, tag=f"indep_{s}"))
            print(json.dumps({"event": "independent_f1", "scene": s, "f1": independent[s]}), flush=True)

    # pre-build training features per scene (fixed budget)
    feats = {}
    for s in SCENES:
        ml = min(int(paths.SCENES[s]["max_length"]), args.maxlen)
        ex = load_span_examples(paths.SCENES[s]["train"], s)
        f, _ = build_training_features(ex[: args.n_examples * 3], tokenizer, ml)
        feats[s] = f[: args.n_examples]
        if not feats[s]:
            raise RuntimeError(f"no features for {s}")

    def train_residual(target_scene: str, with_parent: str | None):
        if with_parent is not None:
            install_adapter_exact(composed, "parent", ADAPTERS[with_parent])
        composed.add_lora("residual", r=args.res_rank, alpha=16.0, dropout=0.05, trainable=True)
        composed.set_gate("residual", 1.0)
        params = composed.parameters_for(["residual"], trainable_only=True)
        opt = torch.optim.AdamW(params, lr=args.lr)
        composed.model.train()
        rows = feats[target_scene]
        losses = []
        for step in range(args.steps):
            batch_rows = [rows[(step * args.batch + i) % len(rows)] for i in range(args.batch)]
            batch = {k: v.to(composed.device) for k, v in
                     collate_features(batch_rows, tokenizer.pad_token_id).items()}
            opt.zero_grad(set_to_none=True)
            loss = composed.model(**batch).loss
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        res_delta = {k: composed.modules[k].slots["residual"].delta().detach().float().cpu()
                     for k in composed.modules}
        composed.remove_slot("residual")
        if with_parent is not None:
            composed.remove_slot("parent")
        composed.model.eval()
        return res_delta, losses

    pairs = [(a, b) for a in SCENES for b in SCENES if a != b]
    sharing_f1, recovery, solo_f1 = {}, {}, {}

    # solo residual baseline (no parent) per scene
    for b in SCENES:
        res, losses = train_residual(b, with_parent=None)
        m = evaluator.evaluate_deltas(b, res, split="dev", subset=True,
                                      subset_size=args.dev_subset, tag=f"solo_res_{b}")
        solo_f1[b] = f1_of(m)
        print(json.dumps({"event": "solo_residual", "scene": b, "f1": solo_f1[b],
                          "final_loss": losses[-1]}), flush=True)

    for a, b in pairs:
        t0 = time.perf_counter()
        res, losses = train_residual(b, with_parent=a)
        combined = {k: parent_deltas[a][k] + res[k] for k in composed.modules}
        m = evaluator.evaluate_deltas(b, combined, split="dev", subset=True,
                                      subset_size=args.dev_subset, tag=f"share_{a}_{b}")
        f1 = f1_of(m)
        key = f"{a}->{b}"
        sharing_f1[key] = f1
        recovery[key] = f1 / independent[b] if independent[b] > 1e-9 else 0.0
        print(json.dumps({"event": "sharing", "pair": key, "f1": f1,
                          "recovery": recovery[key], "final_loss": losses[-1],
                          "seconds": time.perf_counter() - t0}), flush=True)
        (out / "residual_ground_truth.json").write_text(json.dumps(
            {"independent_f1": independent, "solo_residual_f1": solo_f1,
             "sharing_f1": sharing_f1, "recovery": recovery,
             "config": {"res_rank": args.res_rank, "steps": args.steps, "batch": args.batch,
                        "lr": args.lr, "n_examples": args.n_examples, "maxlen": args.maxlen,
                        "dev_subset": args.dev_subset}}, indent=2), encoding="utf-8")

    print(json.dumps({"event": "done", "recovery": recovery}), flush=True)


if __name__ == "__main__":
    main()