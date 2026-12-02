"""TA, TIES and base-activation SSR for the frozen supplemental protocol.

Inputs are full-precision training LoRA packages or dense FP32 deltas keyed
by scene. Outputs are BF16 low-rank files in the same format as independent
adapters. No training or test-set selection occurs in this module.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch

from .packages import FORMAT_VERSION, Package, validate_package


def _scenes_and_modules(sources: Mapping[str, Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    if not sources:
        raise ValueError("merge requires source adapters")
    scenes = sorted(sources)
    module_sets = []
    for scene in scenes:
        source = sources[scene]
        if source.get("kind") == "lora":
            validate_package(source)
            modules = source["modules"]
            if any(v["A"].dtype != torch.float32 or v["B"].dtype != torch.float32 for v in modules.values()):
                raise ValueError("merge sources must retain FP32 training factors")
        else:
            modules = source
            if any(not isinstance(v, torch.Tensor) or v.ndim != 2 or not torch.isfinite(v).all()
                   for v in modules.values()):
                raise ValueError("dense source deltas must be finite matrices")
        module_sets.append(set(modules))
    if not module_sets[0] or any(keys != module_sets[0] for keys in module_sets[1:]):
        raise ValueError("all sources must have identical nonempty module sets")
    return scenes, sorted(module_sets[0])


def _dense(source: Mapping[str, Any], key: str, device: str) -> torch.Tensor:
    if source.get("kind") == "lora":
        value = source["modules"][key]
        return (value["B"].to(device=device, dtype=torch.float32)
                @ value["A"].to(device=device, dtype=torch.float32)) * value["scale"]
    return source[key].to(device=device, dtype=torch.float32)


def _factor_svd(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qb, rb = torch.linalg.qr(b.float(), mode="reduced")
    qa, ra = torch.linalg.qr(a.float().T, mode="reduced")
    u, singular, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    return qb @ u, singular, vh @ qa.T


def _balanced(svd: tuple[torch.Tensor, torch.Tensor, torch.Tensor], rank: int,
              scale: float = 1.0) -> dict[str, Any]:
    u, singular, vh = svd
    if rank < 1 or rank > singular.numel() or not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid output rank or nonpositive merge scale")
    root = (singular[:rank] * scale).sqrt()
    return {"A": (root[:, None] * vh[:rank]).to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "B": (u[:, :rank] * root[None, :]).to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "scale": 1.0}


def _package(modules: dict[str, Any], **metadata: Any) -> Package:
    result = {"format_version": FORMAT_VERSION, "kind": "lora", "modules": modules,
              "metadata": {"factor_dtype": "torch.bfloat16", **metadata}}
    validate_package(result)
    return result


def ta_packages(sources: Mapping[str, Mapping[str, Any]], ranks: Sequence[int] = (8, 16, 18),
                lambdas: Sequence[float] = (0.5, 1, 2, 3, 5), *,
                svd_device: str = "cpu") -> dict[float, dict[int, Package]]:
    """lambda * mean(delta_i), sharing one decomposition across all grids.

    FP32 factors are scaled before BF16 rounding for each lambda; the default
    BF16 package is not multiplied and quantized a second time.
    """
    scenes, modules = _scenes_and_modules(sources)
    ranks, lambdas = sorted(set(ranks)), sorted(set(float(x) for x in lambdas))
    if not ranks or not lambdas or min(lambdas) <= 0:
        raise ValueError("positive ranks and positive lambda grid required")
    outputs = {value: {rank: {} for rank in ranks} for value in lambdas}
    all_packages = all(sources[scene].get("kind") == "lora" for scene in scenes)
    for key in modules:
        if all_packages:
            a = torch.cat([sources[scene]["modules"][key]["A"].to(svd_device) for scene in scenes])
            b = torch.cat([sources[scene]["modules"][key]["B"].to(svd_device)
                           * (sources[scene]["modules"][key]["scale"] / len(scenes))
                           for scene in scenes], dim=1)
            svd = _factor_svd(a, b)
        else:
            merged = torch.stack([_dense(sources[scene], key, svd_device) for scene in scenes]).mean(0)
            svd = torch.linalg.svd(merged, full_matrices=False)
        for value in lambdas:
            for rank in ranks:
                outputs[value][rank][key] = _balanced(svd, rank, value)
    return {value: {rank: _package(values, method="TA", lambda_value=value,
                                  source_scenes=scenes, output_rank=rank,
                                  decomposition="thin_qr_fp32" if all_packages else "dense_fp32")
                    for rank, values in by_rank.items()} for value, by_rank in outputs.items()}


def ties_matrix(deltas: Sequence[torch.Tensor], density: float = 0.2) -> torch.Tensor:
    """Elementwise trim, sign election, and disjoint mean; no density rescale."""
    if not deltas or not 0 < density <= 1:
        raise ValueError("TIES requires deltas and 0 < density <= 1")
    trimmed = []
    for delta in deltas:
        count = max(1, int(density * delta.numel()))
        threshold = torch.topk(delta.abs().reshape(-1), count).values[-1]
        trimmed.append(delta * (delta.abs() >= threshold))
    stack = torch.stack(trimmed)
    elected = stack.sum(0).sign()
    agree = (stack.sign() == elected[None]) & (stack != 0)
    return (stack * agree).sum(0) / agree.sum(0).clamp(min=1) * (elected != 0)


def ties_packages(sources: Mapping[str, Mapping[str, Any]], ranks: Sequence[int] = (8, 16, 18),
                  density: float = 0.2, *, svd_device: str = "cpu") -> dict[int, Package]:
    scenes, modules = _scenes_and_modules(sources)
    ranks = sorted(set(ranks))
    if not ranks:
        raise ValueError("output ranks required")
    outputs = {rank: {} for rank in ranks}
    for key in modules:
        merged = ties_matrix([_dense(sources[scene], key, svd_device) for scene in scenes], density)
        svd = torch.linalg.svd(merged, full_matrices=False)
        for rank in ranks:
            outputs[rank][key] = _balanced(svd, rank)
    return {rank: _package(values, method="TIES", density=density, source_scenes=scenes,
                           output_rank=rank) for rank, values in outputs.items()}


def source_svd_factors(sources: Mapping[str, Mapping[str, Any]], source_rank: int = 8, *,
                       svd_device: str = "cpu") -> dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Balanced SVD sqrt factors for the original source-rank-8 SSR equation."""
    scenes, modules = _scenes_and_modules(sources)
    result = {scene: {} for scene in scenes}
    for scene in scenes:
        for key in modules:
            source = sources[scene]
            if source.get("kind") == "lora":
                values = source["modules"][key]
                u, singular, vh = _factor_svd(values["A"].to(svd_device),
                                              values["B"].to(svd_device) * values["scale"])
            else:
                u, singular, vh = torch.linalg.svd(_dense(source, key, svd_device), full_matrices=False)
            if source_rank < 1 or source_rank > singular.numel():
                raise ValueError("invalid source rank")
            root = singular[:source_rank].sqrt()
            result[scene][key] = ((root[:, None] * vh[:source_rank]).cpu(),
                                  (u[:, :source_rank] * root[None, :]).cpu())
    return result


def capture_base_inputs(composed: Any, scene_train: Mapping[str, Sequence[Any]], *,
                        max_texts: int = 32, max_length: int = 128
                        ) -> tuple[dict[str, dict[str, list[torch.Tensor]]], dict[str, Any]]:
    """Capture each text separately, so 8/32 prefixes reuse one base pass.

    Values may be raw strings or SpanExample objects. All adapter gates are
    disabled during capture and restored afterwards, including on failure.
    """
    if max_texts < 1 or max_length < 1:
        raise ValueError("positive calibration sizes required")
    modules = sorted(composed.modules)
    captured: dict[str, dict[str, list[torch.Tensor]]] = {}
    metadata: dict[str, Any] = {"max_length": max_length, "max_texts": max_texts,
                              "activation_source": "base_only", "scenes": {}}
    old_gates = {key: dict(module.gates) for key, module in composed.modules.items()}
    old_training = composed.model.training
    composed.clear_gates()
    composed.model.eval()
    try:
        for scene, values in scene_train.items():
            texts = [item if isinstance(item, str) else item.text for item in values[:max_texts]]
            if len(texts) < max_texts:
                raise ValueError(f"{scene} has fewer than {max_texts} calibration texts")
            captured[scene] = {key: [] for key in modules}
            hooks = []
            for key in modules:
                def capture(module: Any, args: tuple[Any, ...], *, target: str = key) -> None:
                    x = args[0]
                    captured[scene][target].append(x.detach().reshape(-1, x.shape[-1]).T.cpu().clone())
                hooks.append(composed.modules[key].register_forward_pre_hook(capture))
            token_counts = []
            try:
                with torch.inference_mode():
                    for text in texts:
                        encoded = composed.tokenizer(text, add_special_tokens=False, return_tensors="pt",
                                                     truncation=True, max_length=max_length)
                        token_counts.append(int(encoded["input_ids"].shape[1]))
                        composed.model(**{key: value.to(composed.device) for key, value in encoded.items()})
            finally:
                for hook in hooks:
                    hook.remove()
            if any(len(items) != len(texts) for items in captured[scene].values()):
                raise RuntimeError("each adapted module must be invoked once per calibration text")
            metadata["scenes"][scene] = {"texts": len(texts), "tokens": sum(token_counts),
                                         "tokens_per_text": token_counts}
    finally:
        for key, gates in old_gates.items():
            composed.modules[key].gates = gates
        composed.model.train(old_training)
    return captured, metadata


def select_calibration_inputs(captured: Mapping[str, Mapping[str, Sequence[torch.Tensor]]],
                              count: int) -> dict[str, dict[str, torch.Tensor]]:
    if count < 1:
        raise ValueError("positive calibration sentence count required")
    result = {}
    for scene, modules in captured.items():
        if any(len(items) < count for items in modules.values()):
            raise ValueError(f"insufficient captured calibration sentences for {scene}")
        result[scene] = {key: torch.cat(list(items[:count]), dim=1) for key, items in modules.items()}
    return result


def ssr_packages(sources: Mapping[str, Mapping[str, Any]],
                  calib_inputs: Mapping[str, Mapping[str, torch.Tensor]],
                  ranks: Sequence[int] = (8, 16, 18), *, source_rank: int = 8,
                  svd_device: str = "cpu",
                  factors: Mapping[str, Mapping[str, tuple[torch.Tensor, torch.Tensor]]] | None = None
                  ) -> tuple[dict[int, Package], dict[str, Any]]:
    """SSR's Q @ pinv(G), with explicit K*r Gram diagnostics.

    Uses base hidden states, preserving the existing cross-domain adaptation
    of SSR. Output rank changes do not alter the source Gram dimensions.
    """
    scenes, modules = _scenes_and_modules(sources)
    if set(calib_inputs) != set(scenes):
        raise ValueError("SSR calibration scenes must equal source scenes")
    ranks = sorted(set(ranks))
    if not ranks:
        raise ValueError("output ranks required")
    factors = factors or source_svd_factors(sources, source_rank, svd_device=svd_device)
    outputs = {rank: {} for rank in ranks}
    diagnostics: dict[str, Any] = {"source_scenes": scenes, "source_rank": source_rank,
                                   "activation_source": "base_only", "solver": "torch.linalg.pinv",
                                   "per_module": {}}
    for key in modules:
        a_parts = [factors[scene][key][0].to(svd_device).float() for scene in scenes]
        b_parts = [factors[scene][key][1].to(svd_device).float() for scene in scenes]
        if any(a.shape[0] != source_rank for a in a_parts):
            raise ValueError("SSR source factor rank mismatch")
        a_comb, b_comb = torch.cat(a_parts), torch.cat(b_parts, dim=1)
        gram_size = len(scenes) * source_rank
        gram = torch.zeros(gram_size, gram_size, device=svd_device, dtype=torch.float32)
        q = torch.zeros_like(gram)
        token_counts = {}
        for index, scene in enumerate(scenes):
            x = calib_inputs[scene][key].to(svd_device).float()
            if x.ndim != 2 or x.shape[0] != a_comb.shape[1] or x.shape[1] == 0:
                raise ValueError(f"invalid SSR calibration activations: {scene}/{key}")
            z = a_comb @ x
            gram += z @ z.T
            q[index * source_rank:(index + 1) * source_rank] += (a_parts[index] @ x) @ z.T
            token_counts[scene] = x.shape[1]
        route = q @ torch.linalg.pinv(gram)
        spectrum = torch.linalg.svdvals(gram)
        tolerance = float(spectrum[0]) * gram_size * torch.finfo(torch.float32).eps
        effective_rank = int((spectrum > tolerance).sum())
        finite = bool(torch.isfinite(gram).all() and torch.isfinite(q).all() and torch.isfinite(route).all())
        if not finite:
            raise ValueError(f"nonfinite SSR system for {key}")
        diagnostics["per_module"][key] = {
            "gram_shape": list(gram.shape), "effective_rank": effective_rank,
            "spectrum": spectrum.cpu().tolist(), "rank_tolerance": tolerance,
            "condition_number": float(spectrum[0] / spectrum[-1]) if effective_rank == gram_size else None,
            "nonzero_condition_number": float(spectrum[0] / spectrum[effective_rank - 1]) if effective_rank else None,
            "route_frobenius": float(torch.linalg.vector_norm(route)), "finite": finite,
            "calibration_tokens": token_counts,
        }
        # rank(B_comb @ R @ A_comb) <= K*r: a small SVD is sufficient.
        svd = _factor_svd(a_comb, b_comb @ route)
        for rank in ranks:
            outputs[rank][key] = _balanced(svd, rank)
    packages = {rank: _package(values, method="SSR", source_rank=source_rank, source_scenes=scenes,
                               output_rank=rank, activation_source="base_only")
                for rank, values in outputs.items()}
    return packages, diagnostics
