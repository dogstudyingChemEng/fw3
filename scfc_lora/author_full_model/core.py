"""Input conversion and lossless persistence for the original full-model DARE API.

All merging arithmetic lives in the pinned, unmodified MergeLM checkout. This
module supplies ordinary complete models, including their unchanged parameters.
An absolute-weight overlay is only a lossless storage format: reconstruction
copies complete parameter tensors into a normal model, never a residual slot.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import torch
from torch import nn

from scfc_lora.official_dare.bridge import (
    DEFAULT_UPSTREAM, OFFICIAL_COMMIT, _LOCK, _load_official,
)


def tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    raw = tensor.reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw).cast('B')).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_model(model: nn.Module) -> None:
    if not isinstance(model, nn.Module):
        raise TypeError('Expected an ordinary complete nn.Module model')
    if any(type(module).__module__ == 'scfc_lora.lora_composition'
           for module in model.modules()):
        raise ValueError('Composed adapter modules are not allowed in the full-model path')
    parameters = list(model.named_parameters())
    if not parameters:
        raise ValueError('Complete model must have parameters')
    for name, value in parameters:
        if value.device.type != 'cpu' or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f'Full-model parameters must be finite CPU FP32: {name}')


def parameter_manifest(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Include every parameter name, with tied aliases referring to one identity."""
    canonical = {}
    result = {}
    for name, value in model.named_parameters(remove_duplicate=False):
        owner = canonical.setdefault(id(value), name)
        if owner == name:
            digest = tensor_sha256(value)
        else:
            digest = result[owner]['sha256']
        result[name] = {'shape': list(value.shape), 'dtype': str(value.dtype),
                        'sha256': digest, 'canonical_name': owner}
    return result


def parameter_manifest_sha256(manifest: dict) -> str:
    """Hash the canonical full parameter manifest, including every tied alias."""
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def buffer_manifest(model: nn.Module) -> dict[str, dict[str, Any]]:
    return {name: {'shape': list(value.shape), 'dtype': str(value.dtype),
                   'sha256': tensor_sha256(value)}
            for name, value in model.named_buffers(remove_duplicate=False)}


def _same_structure(reference: nn.Module, model: nn.Module) -> None:
    first = list(reference.named_parameters(remove_duplicate=False))
    second = list(model.named_parameters(remove_duplicate=False))
    if [n for n, _ in first] != [n for n, _ in second]:
        raise ValueError('Full-model parameter names/order differ')
    reference_aliases, current_aliases = {}, {}
    for (name, ref), (_, value) in zip(first, second):
        if ref.shape != value.shape or ref.dtype != value.dtype:
            raise ValueError(f'Full-model parameter shape/dtype differs: {name}')
        if reference_aliases.setdefault(id(ref), name) != current_aliases.setdefault(id(value), name):
            raise ValueError(f'Tied parameter identity differs: {name}')
    if buffer_manifest(reference) != buffer_manifest(model):
        raise ValueError('Full-model buffers differ; parameter-only conversion cannot discard them')


def load_base(model_path: str | Path) -> nn.Module:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), local_files_only=True, dtype=torch.float32,
        device_map='cpu', attn_implementation='sdpa')
    model.requires_grad_(False)
    model.eval()
    _validate_model(model)
    return model


@torch.no_grad()
def move_for_inference(model: nn.Module, device: str | torch.device, dtype: torch.dtype) -> nn.Module:
    """Cast full parameters while moving buffers without changing their precision.

    HF loaders retain FP32 RoPE buffers when loading BF16 parameters. A blanket
    ``model.to(dtype=...)`` also rounds those buffers, so move each tensor by its
    role instead. Cache by identity to preserve tied parameters and buffers,
    including direct tensor aliases such as Llama's ``original_inv_freq``.
    """
    if not dtype.is_floating_point:
        raise ValueError('Inference parameter dtype must be floating point')
    device = torch.device(device)
    modules = list(model.modules())
    moved_parameters, moved_buffers = {}, {}
    buffer_ids = {id(value) for module in modules for value in module._buffers.values() if value is not None}
    buffer_aliases = [(module, name, value) for module in modules for name, value in vars(module).items()
                      if isinstance(value, torch.Tensor) and id(value) in buffer_ids]
    for module in modules:
        for name, parameter in module._parameters.items():
            if parameter is None:
                continue
            if id(parameter) not in moved_parameters:
                target_dtype = dtype if parameter.is_floating_point() else parameter.dtype
                moved_parameters[id(parameter)] = nn.Parameter(
                    parameter.detach().to(device=device, dtype=target_dtype), requires_grad=False)
            module._parameters[name] = moved_parameters[id(parameter)]
        for name, buffer in module._buffers.items():
            if buffer is None:
                continue
            if id(buffer) not in moved_buffers:
                moved_buffers[id(buffer)] = buffer.to(device=device)
            module._buffers[name] = moved_buffers[id(buffer)]
    for module, name, original in buffer_aliases:
        setattr(module, name, moved_buffers[id(original)])
    model.eval()
    return model


@torch.no_grad()
def convert_lora(base: nn.Module, package: dict) -> nn.Module:
    """Materialize theta_s = theta_0 + scale * B @ A in a complete FP32 model."""
    _validate_model(base)
    if package.get('kind') != 'lora' or not package.get('modules'):
        raise ValueError('Expected a nonempty LoRA package')
    result = copy.deepcopy(base)
    for name, values in package['modules'].items():
        module = result.get_submodule(name)
        if not isinstance(module, nn.Linear):
            raise ValueError(f'LoRA target must be an ordinary linear layer: {name}')
        a, b, scale = values['A'], values['B'], values['scale']
        if (a.device.type != 'cpu' or b.device.type != 'cpu'
                or a.dtype != torch.float32 or b.dtype != torch.float32
                or a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]
                or not math.isfinite(scale) or not torch.isfinite(a).all()
                or not torch.isfinite(b).all()):
            raise ValueError(f'Input conversion requires finite FP32 source factors: {name}')
        update = (b @ a) * float(scale)
        if update.shape != module.weight.shape:
            raise ValueError(f'LoRA matrix shape differs from full-model weight: {name}')
        module.weight.add_(update)
    result.requires_grad_(False)
    result.eval()
    _validate_model(result)
    return result


def _arguments(p: float, mask_seed: int) -> float:
    if isinstance(p, bool) or not math.isfinite(p) or not 0 <= p < 1:
        raise ValueError('Drop rate must be finite and in [0,1)')
    if isinstance(mask_seed, bool) or not isinstance(mask_seed, int) or not 0 <= mask_seed < 2**63:
        raise ValueError('Mask seed must be a nonnegative integer below 2**63')
    return float(p)


def _inputs(base, sources):
    _validate_model(base)
    if not sources:
        raise ValueError('No complete source models')
    if len({id(model) for model in [base, *sources]}) != len(sources) + 1:
        raise ValueError('Base and each source must be distinct complete model objects')
    for source in sources:
        _validate_model(source)
        _same_structure(base, source)
    return {'base_parameters': parameter_manifest(base),
            'source_parameters': [parameter_manifest(source) for source in sources],
            'buffers': buffer_manifest(base),
            'parameter_order': [name for name, _ in base.named_parameters()],
            'full_parameter_count': sum(value.numel() for value in base.parameters()),
            'source_count': len(sources)}


@torch.no_grad()
def merge_full_models(
    base: nn.Module, sources: list[nn.Module], p: float,
    upstream_path: str | Path = DEFAULT_UPSTREAM, commit: str = OFFICIAL_COMMIT,
    mask_seed: int = 0,
) -> tuple[nn.Module, dict]:
    """Run original get_merged_model on full weights; base/sources are consumed."""
    p = _arguments(p, mask_seed)
    if len(sources) < 2:
        raise ValueError('Use at least two complete models for model merging')
    inputs = _inputs(base, sources)
    with _LOCK, torch.random.fork_rng(devices=[]):
        method_class, upstream = _load_official(upstream_path, commit)
        expected = Path(upstream['path']) / 'model_merging_methods/merging_methods.py'
        if Path(method_class.get_merged_model.__code__.co_filename).resolve() != expected:
            raise RuntimeError('get_merged_model is not the original author callable')
        torch.random.default_generator.manual_seed(mask_seed)
        rng_before = tensor_sha256(torch.random.get_rng_state())
        result = method_class('mask_merging').get_merged_model(
            merged_model=base, models_to_merge=sources, exclude_param_names_regex=[],
            weight_format='delta_weight', weight_mask_rates=[p] * len(sources),
            use_weight_rescale=True, mask_strategy='random',
            mask_apply_method='average_merging', models_use_deepcopy=False)
        rng_after = tensor_sha256(torch.random.get_rng_state())
    if result is not base:
        raise RuntimeError('Author get_merged_model returned an unexpected model object')
    _validate_model(result)
    return result, {'status': 'complete', 'operation': 'official_dare_average_merging',
                    'upstream': upstream, 'drop_rate': p, 'p': p, 'mask_seed': mask_seed,
                    'method': 'mask_merging', 'source_count': len(sources),
                    'parameter_count': inputs['full_parameter_count'],
                    'parameter_order': inputs['parameter_order'],
                    'weight_format': 'delta_weight', 'mask_strategy': 'random',
                    'use_weight_rescale': True, 'exclude_param_names_regex': [],
                    'mask_apply_method': 'average_merging', 'source_mutation': True,
                    'base_mutation': True, 'zero_reference': False, 'svd_truncation': False,
                    'input_inventory': inputs, 'output_parameters': parameter_manifest(result),
                    'rng_before_sha256': rng_before, 'rng_after_sha256': rng_after,
                    'official_entrypoint': 'MergingMethod.get_merged_model'}


@torch.no_grad()
def single_full_model(
    base: nn.Module, source: nn.Module, p: float,
    upstream_path: str | Path = DEFAULT_UPSTREAM, commit: str = OFFICIAL_COMMIT,
    mask_seed: int = 0,
) -> tuple[nn.Module, dict]:
    """Use the exact original single-model mask_model_weights + parameter copy."""
    p = _arguments(p, mask_seed)
    inputs = _inputs(base, [source])
    with _LOCK, torch.random.fork_rng(devices=[]):
        method_class, upstream = _load_official(upstream_path, commit)
        mask_model_weights = method_class.merging_models.__globals__['mask_model_weights']
        expected = Path(upstream['path']) / 'model_merging_methods/mask_weights_utils.py'
        if Path(mask_model_weights.__code__.co_filename).resolve() != expected:
            raise RuntimeError('mask_model_weights is not the original author callable')
        torch.random.default_generator.manual_seed(mask_seed)
        rng_before = tensor_sha256(torch.random.get_rng_state())
        masked = mask_model_weights(
            finetuned_model=source, pretrained_model=base, exclude_param_names_regex=[],
            weight_format='delta_weight', weight_mask_rate=p,
            use_weight_rescale=True, mask_strategy='random')
        method_class('mask_merging').copy_params_to_model(params=masked, model=source)
        rng_after = tensor_sha256(torch.random.get_rng_state())
    _validate_model(source)
    if parameter_manifest(base) != inputs['base_parameters']:
        raise RuntimeError('Single-model DARE changed the reference base')
    return source, {'status': 'complete', 'operation': 'official_single_model_dare',
                    'upstream': upstream, 'drop_rate': p, 'p': p, 'mask_seed': mask_seed,
                    'method': 'mask_model_weights', 'source_count': 1,
                    'parameter_count': inputs['full_parameter_count'],
                    'parameter_order': inputs['parameter_order'], 'mask_apply_method': None,
                    'weight_format': 'delta_weight', 'mask_strategy': 'random',
                    'use_weight_rescale': True, 'exclude_param_names_regex': [],
                    'source_mutation': True, 'base_mutation': False,
                    'zero_reference': False, 'svd_truncation': False,
                    'input_inventory': inputs, 'output_parameters': parameter_manifest(source),
                    'rng_before_sha256': rng_before, 'rng_after_sha256': rng_after,
                    'official_entrypoint': 'mask_model_weights + MergingMethod.copy_params_to_model'}


@torch.no_grad()
def save_full_overlay(
    model: nn.Module, pristine_base: nn.Module, path: str | Path, metadata: dict,
    *, max_payload_bytes: int = 2**30, disk_margin_bytes: int = 2**30,
) -> dict:
    """Save changed absolute parameters; fail rather than omit any differing tensor."""
    _validate_model(model)
    _validate_model(pristine_base)
    _same_structure(pristine_base, model)
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if max_payload_bytes <= 0 or disk_margin_bytes < 0:
        raise ValueError('Invalid overlay storage budget')
    base_parameters = dict(pristine_base.named_parameters())
    changed = {name: value for name, value in model.named_parameters()
               if not torch.equal(value, base_parameters[name])}
    payload = sum(value.numel() * value.element_size() for value in changed.values())
    if payload > max_payload_bytes:
        raise ValueError(f'All differing parameters require {payload} bytes; budget={max_payload_bytes}')
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic temporary serialization needs one complete output plus conservative metadata allowance.
    required = payload + disk_margin_bytes + 2**20
    if shutil.disk_usage(path.parent).free < required:
        raise OSError(f'Insufficient free disk for exact absolute-weight overlay: need {required}')
    package = {'format_version': 1, 'kind': 'full_model_absolute_weight_overlay_fp32',
               'metadata': metadata, 'base_parameters': parameter_manifest(pristine_base),
               'output_parameters': parameter_manifest(model), 'buffers': buffer_manifest(model),
               'absolute_weights': {name: value.detach().clone().contiguous() for name, value in changed.items()},
               'payload_bytes': payload}
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        torch.save(package, name)
        recovered = torch.load(name, map_location='cpu', weights_only=True)
        if set(recovered['absolute_weights']) != set(changed):
            raise RuntimeError('Serialized absolute-weight inventory changed')
        for key, value in recovered['absolute_weights'].items():
            if not torch.equal(value, changed[key]):
                raise RuntimeError(f'Absolute-weight serialization changed {key}')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return {'path': str(path.resolve()), 'sha256': file_sha256(path),
            'metadata': metadata,
            'file_bytes': path.stat().st_size, 'payload_bytes': payload,
            'changed_parameter_count': len(changed), 'changed_parameter_names': list(changed),
            'full_parameter_name_count': len(package['output_parameters']),
            'roundtrip_exact': True, 'storage': 'absolute_complete_parameter_tensors_not_deltas',
            'full_parameter_sha256': parameter_manifest_sha256(package['output_parameters']),
            'base_parameter_sha256': parameter_manifest_sha256(package['base_parameters']),
            'output_parameters': package['output_parameters'], 'base_parameters': package['base_parameters']}


@torch.no_grad()
def load_full_overlay(base: nn.Module, path: str | Path, *, copy_base: bool = True) -> nn.Module:
    """Reconstruct ordinary complete model weights and verify every parameter hash."""
    _validate_model(base)
    package = torch.load(path, map_location='cpu', weights_only=True)
    if package.get('format_version') != 1 or package.get('kind') != 'full_model_absolute_weight_overlay_fp32':
        raise ValueError('Unsupported complete-model storage format')
    if parameter_manifest(base) != package['base_parameters'] or buffer_manifest(base) != package['buffers']:
        raise ValueError('Wrong pristine reference model for full-model reconstruction')
    result = copy.deepcopy(base) if copy_base else base
    parameters = dict(result.named_parameters())
    if set(package['absolute_weights']) - set(parameters):
        raise ValueError('Overlay contains unknown parameter names')
    for name, value in package['absolute_weights'].items():
        if (value.dtype != torch.float32 or value.device.type != 'cpu'
                or value.shape != parameters[name].shape or not torch.isfinite(value).all()):
            raise ValueError(f'Invalid absolute complete-model weight: {name}')
        parameters[name].copy_(value)
    if parameter_manifest(result) != package['output_parameters'] or buffer_manifest(result) != package['buffers']:
        raise ValueError('Reconstructed complete model does not match every recorded tensor')
    result.requires_grad_(False)
    result.eval()
    return result
