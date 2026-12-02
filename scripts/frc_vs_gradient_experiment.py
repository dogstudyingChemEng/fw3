#!/usr/bin/env python3
"""Controlled test of the SCFC compatibility claim (findings.md H2).

Question: does function-response compatibility (FRC) predict parameter-sharing
benefit better than gradient similarity (TreeLoRA's signal), parameter-space
similarity, text-prototype similarity, or schema similarity?

Design
------
* Units: the 4 trained v3 control scenarios (conll2003, scierc, wnut17, fewnerd).
* Predictors (pairwise, training-free except gradient):
    - FRC: cosine of per-module AD-JVP function signatures (project's rigorous FRC).
    - gradient: cosine / L1 of base q_proj/v_proj loss gradients on a fixed probe
      batch per scene (TreeLoRA-style signal, computed at the frozen base).
    - parameter: cosine of adapter weight deltas.
    - text: cosine of frozen-base text prototypes.
    - schema: Jaccard of entity-type sets.
* Ground truth: sharing benefit = transfer retention. For ordered pair (a, b),
  evaluate scene b under adapter a (zero-shot share) vs under its own adapter b
  (independent), on the SAME isolated dev subset, SAME BF16 precision:
      retention(a->b) = F1_b(adapter_a) / F1_b(adapter_b).
* Analysis: Spearman/Pearson of each predictor vs retention across the 12 ordered
  pairs, with bootstrap CIs; explicit FRC-vs-gradient comparison.

Safety: runs on physical GPU1 only (CUDA_VISIBLE_DEVICES=1). Reuses the active
campaign's trained adapters / prototypes READ-ONLY. Writes only to a fresh output
directory and its own JVP cache. Never modifies campaign code or artifacts.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")  # physical GPU1; GPU3 prohibited

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCENES = ["conll2003", "scierc", "wnut17", "fewnerd"]
MANIFEST = ROOT / "artifacts/v3_controls_preflight_20261113/splits_seed20261113/manifest.json"
CAMPAIGN = ROOT / "artifacts/v3_controls/recovery_20261115T070834Z"
ADAPTERS = json.loads((CAMPAIGN / "adapters.json").read_text(encoding="utf-8"))
PROTO_DIR = CAMPAIGN / "assets/prototype_cache"


def _layer_index(module_key: str) -> int:
    parts = module_key.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts):
            return int(parts[i + 1])
    return -1


def cosine(a, b) -> float:
    x = torch.as_tensor(a).float().reshape(-1)
    y = torch.as_tensor(b).float().reshape(-1)
    denom = float(x.norm() * y.norm())
    return 0.0 if denom <= 1e-20 else float(torch.dot(x, y) / denom)


def spearman(x, y) -> float:
    from scipy.stats import spearmanr
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def pearson(x, y) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def bootstrap_corr_diff(pred_a, pred_b, truth, n_boot=2000, seed=0):
    """Bootstrap CI for spearman(pred_a, truth) - spearman(pred_b, truth)."""
    rng = np.random.default_rng(seed)
    n = len(truth)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ra = spearman(np.asarray(pred_a)[idx], np.asarray(truth)[idx])
        rb = spearman(np.asarray(pred_b)[idx], np.asarray(truth)[idx])
        if np.isfinite(ra) and np.isfinite(rb):
            diffs.append(ra - rb)
    if not diffs:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    diffs = np.asarray(diffs)
    return {"mean": float(diffs.mean()), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "n_boot": len(diffs)}


def compute_gradient_signature(composed, scene, paths, grad_batch, grad_maxlen):
    """Gradient of the scene's generative loss w.r.t. frozen-base q_proj/v_proj weights."""
    from scfc_lora.span_data import load_span_examples
    from scfc_lora.independent_lora import build_training_features
    from scfc_lora.generative import collate_features

    tokenizer = composed.tokenizer
    max_length = min(int(paths.SCENES[scene]["max_length"]), grad_maxlen)
    examples = load_span_examples(paths.SCENES[scene]["train"], scene)
    features, _ = build_training_features(examples[: grad_batch * 4], tokenizer, max_length)
    features = features[:grad_batch]
    if not features:
        raise RuntimeError(f"no gradient features for {scene}")
    batch = {k: v.to(composed.device) for k, v in
             collate_features(features, tokenizer.pad_token_id).items()}

    keys = [k for k in composed.modules if k.endswith(("q_proj", "v_proj"))]
    weights = {k: composed.modules[k].base.weight for k in keys}
    saved = {k: w.requires_grad for k, w in weights.items()}
    for w in weights.values():
        w.requires_grad_(True)
        if w.grad is not None:
            w.grad = None
    composed.model.eval()
    try:
        loss = composed.model(**batch).loss
        loss.backward()
        grad = torch.cat([weights[k].grad.detach().float().cpu().reshape(-1) for k in keys])
    finally:
        for k, w in weights.items():
            w.requires_grad_(saved[k])
            w.grad = None
    return grad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--dev-subset", type=int, default=1024)
    ap.add_argument("--frc-layers", default="0,7,15")
    ap.add_argument("--grad-batch", type=int, default=4)
    ap.add_argument("--grad-maxlen", type=int, default=512)
    ap.add_argument("--skip-frc", action="store_true")
    ap.add_argument("--skip-gradient", action="store_true")
    args = ap.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    frc_layers = {int(x) for x in args.frc_layers.split(",")}
    t0 = time.perf_counter()

    from scfc_select_v3.controls_data import activate_control_splits
    manifest = activate_control_splits(MANIFEST)  # repoint SCENES to isolated split
    from scfc_select_v2 import paths
    from scfc_select_v3.gpu_evaluate import GPUEvaluator
    from scfc_select_v3.compatibility import (function_response_similarity,
                                              parameter_similarity,
                                              text_prototype_similarity,
                                              schema_similarity)
    from scfc_lora.shared_baseline import adapter_deltas
    from scfc_lora.schema import SchemaRegistry

    print(json.dumps({"event": "start", "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "dev_subset": args.dev_subset, "frc_layers": sorted(frc_layers)}), flush=True)

    evaluator = GPUEvaluator(out / "eval", device="cuda:0", dtype="bfloat16", batch_size=32)
    composed = evaluator.composed

    # ---- load static assets ----
    deltas = {s: adapter_deltas(ADAPTERS[s]) for s in SCENES}
    protos = {s: torch.load(PROTO_DIR / f"{s}.pt", map_location="cpu", weights_only=True) for s in SCENES}
    registry = SchemaRegistry.load(str(paths.SCHEMA_PATH))
    types = {s: registry.require(s).entity_types for s in SCENES}

    # ---- FRC signatures (AD-JVP) on a fixed module subset ----
    phi = {s: {} for s in SCENES}
    if not args.skip_frc:
        from scfc_select_v3.jvp_signatures import JVPSignatureBank
        bank = JVPSignatureBank(composed, out / "jvp_cache")
        for s in SCENES:
            subset = {k: v for k, v in deltas[s].items()
                      if _layer_index(k) in frc_layers and k.endswith(("q_proj", "v_proj"))}
            phi[s] = {k: t.detach().cpu() for k, t in bank.delta_signatures(subset).items()}
            print(json.dumps({"event": "frc_done", "scene": s, "modules": len(phi[s])}), flush=True)

    # ---- gradient signatures ----
    grad = {}
    if not args.skip_gradient:
        for s in SCENES:
            grad[s] = compute_gradient_signature(composed, s, paths, args.grad_batch, args.grad_maxlen)
            print(json.dumps({"event": "grad_done", "scene": s, "dim": int(grad[s].numel())}), flush=True)

    # ---- pairwise predictors ----
    pairs = [(a, b) for a in SCENES for b in SCENES if a != b]
    predictors = {name: {} for name in ("frc", "gradient_cos", "gradient_l1", "parameter", "text", "schema")}
    for a, b in pairs:
        key = f"{a}->{b}"
        if phi[a] and phi[b]:
            predictors["frc"][key] = function_response_similarity(phi[a], phi[b])
        if grad:
            predictors["gradient_cos"][key] = cosine(grad[a], grad[b])
            predictors["gradient_l1"][key] = float((grad[a] - grad[b]).abs().mean())
        predictors["parameter"][key] = parameter_similarity(deltas[a], deltas[b])
        predictors["text"][key] = text_prototype_similarity(protos[a], protos[b])
        predictors["schema"][key] = schema_similarity(types[a], types[b])

    (out / "predictors.json").write_text(json.dumps(predictors, indent=2), encoding="utf-8")
    print(json.dumps({"event": "predictors_saved"}), flush=True)

    # ---- ground truth: independent + transfer F1 ----
    def f1_of(metrics):
        if "f1" in metrics:
            return float(metrics["f1"])
        return float(metrics.get("span_multiset", {}).get("f1", 0.0))

    independent = {}
    for s in SCENES:
        m = evaluator.evaluate_adapter(s, ADAPTERS[s], split="dev", subset=True,
                                       subset_size=args.dev_subset, tag=f"indep_{s}")
        independent[s] = f1_of(m)
        print(json.dumps({"event": "independent_f1", "scene": s, "f1": independent[s]}), flush=True)

    transfer = {}
    for a, b in pairs:
        m = evaluator.evaluate_adapter(b, ADAPTERS[a], split="dev", subset=True,
                                       subset_size=args.dev_subset, tag=f"transfer_{a}_{b}")
        transfer[f"{a}->{b}"] = f1_of(m)
        print(json.dumps({"event": "transfer_f1", "pair": f"{a}->{b}", "f1": transfer[f"{a}->{b}"]}), flush=True)

    retention = {k: (transfer[k] / independent[b] if independent[b] > 1e-9 else 0.0)
                 for k, (a, b) in zip(transfer, pairs)}
    ground_truth = {"independent_f1": independent, "transfer_f1": transfer, "retention": retention,
                    "dev_subset": args.dev_subset, "split": "isolated_dev", "dtype": "bfloat16"}
    (out / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

    # ---- analysis ----
    ordered = [f"{a}->{b}" for a, b in pairs]
    truth = np.array([retention[k] for k in ordered])
    analysis = {"n_pairs": len(ordered), "retention_mean": float(truth.mean()),
                "retention_std": float(truth.std()), "predictors": {}}
    for name, vals in predictors.items():
        if not vals:
            continue
        x = np.array([vals[k] for k in ordered])
        analysis["predictors"][name] = {"spearman": spearman(x, truth), "pearson": pearson(x, truth),
                                        "values": {k: float(vals[k]) for k in ordered}}
    if "frc" in analysis["predictors"] and "gradient_cos" in analysis["predictors"]:
        analysis["frc_minus_gradient_cos"] = bootstrap_corr_diff(
            [predictors["frc"][k] for k in ordered],
            [predictors["gradient_cos"][k] for k in ordered], truth)
    if "frc" in analysis["predictors"] and "parameter" in analysis["predictors"]:
        analysis["frc_minus_parameter"] = bootstrap_corr_diff(
            [predictors["frc"][k] for k in ordered],
            [predictors["parameter"][k] for k in ordered], truth)
    analysis["elapsed_seconds"] = time.perf_counter() - t0
    analysis["created_utc"] = datetime.now(timezone.utc).isoformat()
    (out / "analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    print(json.dumps({"event": "done", "elapsed_s": analysis["elapsed_seconds"],
                      "spearman": {k: v["spearman"] for k, v in analysis["predictors"].items()},
                      "frc_minus_gradient_cos": analysis.get("frc_minus_gradient_cos")}), flush=True)


if __name__ == "__main__":
    main()