"""Post-review p=0 witnesses and untruncated, development-only merge diagnostics.

This module does not change the frozen low-rank implementations. Dense updates
are serialized as FP32 and evaluated through a separate additive FP32 linear
slot. They are diagnostics, not storage-matched deployment competitors: the
old BF16 factors also have a different multiplication/rounding path.
"""
from __future__ import annotations

import math
import os
import tempfile
import time
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from scfc_lora.review_supplement.dare import (
    MASK_VERSION, _fp32_context, _sources, _svd, dare_config_id,
    drop_and_rescale, mask_seed, mask_uniform,
)
from scfc_lora.supplement.merges import _factor_svd, ta_packages
from scfc_lora.supplement.packages import load_package
from scfc_lora.supplement.runtime import (
    atomic_json, build_model, clear_slots, evaluate, file_hash, precision_settings,
)


RANKS = (8, 16, 18)
LAMBDAS = (0.5, 1.0, 2.0)
DEFAULT_TOLERANCES = {"dense_relative": 1e-6, "fp32_truncated_relative": 1e-4,
                      "bf16_deployment_relative": 1e-2}
PRECISION_CAVEAT = (
    "Dense FP32 additive linear diagnostics remove the output-rank constraint; "
    "old deployments use BF16 stored factors promoted to FP32 and two linear "
    "operations. Score differences may include storage rounding and arithmetic "
    "order effects and cannot be attributed solely to truncation."
)


def matrix_error(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, Any]:
    if actual.shape != reference.shape or not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise ValueError("Matrix comparison requires equal finite shapes")
    difference = actual.float() - reference.float()
    numerator = float(torch.linalg.vector_norm(difference))
    denominator = float(torch.linalg.vector_norm(reference.float()))
    return {"max_absolute": float(difference.abs().max()), "frobenius": numerator,
            "reference_frobenius": denominator,
            "relative_frobenius": numerator / max(denominator, 1e-30),
            "zero_reference": denominator == 0,
            "exact_equal": bool(torch.equal(actual, reference))}


def _comparison_key(value: float, rank: int) -> str:
    return f"lambda_{value:g}_rank_{rank}"


def _ta_name(value: float, rank: int) -> str:
    return f"ta_l{format(value, 'g').replace('.', 'p')}_r{rank}"


def _specs(candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result, names = [], set()
    for raw in candidates:
        name, p, value = str(raw['name']), float(raw['drop_rate']), float(raw['lambda_value'])
        if not name or name in names or Path(name).name != name or name in {'.', '..'}:
            raise ValueError("Candidate identities must be unique safe directory names")
        if not math.isfinite(p) or not 0 <= p < 1 or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid dense candidate probability or lambda")
        names.add(name)
        result.append({'name': name, 'drop_rate': p, 'lambda_value': value})
    if not result or not any(row['drop_rate'] == 0 for row in result):
        raise ValueError("Dense diagnostics require a p=0 TA reference")
    return result


def _rebuild(package: dict, module: str, device: torch.device) -> torch.Tensor:
    values = package['modules'][module]
    return (values['B'].to(device).float() @ values['A'].to(device).float()) * values['scale']


def _balanced_reconstruction(svd, rank: int, value: float, *, bf16: bool) -> torch.Tensor:
    u, singular, vh = svd
    root = (singular[:rank] * value).sqrt()
    a, b = root[:, None] * vh[:rank], u[:, :rank] * root[None]
    if bf16:
        a, b = a.bfloat16().float(), b.bfloat16().float()
    return b @ a


@torch.no_grad()
def build_dense_candidates(
    sources: Mapping[str, dict], candidates: Sequence[Mapping[str, Any]], *, seed: int,
    device: str = 'cuda:0', ranks: Sequence[int] = RANKS,
    lambdas: Sequence[float] = LAMBDAS, allow_cpu_for_tests: bool = False,
    old_ta: Mapping[str, dict] | None = None,
    old_dare: Mapping[str, dict] | None = None,
    old_diagnostics: Mapping[str, Any] | None = None,
    tolerances: Mapping[str, float] | None = None,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    """Stream real effective updates and audit p=0 without any generation data.

    The independent TA matrix uses stack/mean, while DARE uses its frozen
    drop-and-rescale implementation and streaming add order. The thin-QR path
    is evaluated both before BF16 rounding and through actual ta_packages.
    Only p=0 needs a dense SVD: all nine rank/lambda diagnostics reuse it.
    """
    target = torch.device(device)
    if target.type != 'cuda' and not (target.type == 'cpu' and allow_cpu_for_tests):
        raise ValueError('Formal dense diagnostics require CUDA; CPU is toy-only')
    if target.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    scenes, modules = _sources(sources)
    specs = _specs(candidates)
    ranks = tuple(sorted(set(ranks)))
    lambdas = tuple(sorted(set(float(v) for v in lambdas)))
    if (not ranks or any(not isinstance(r, int) or isinstance(r, bool) or r < 1 for r in ranks)
            or not lambdas or any(not math.isfinite(v) or v <= 0 for v in lambdas)):
        raise ValueError('Positive integer ranks and finite positive lambdas required')
    limits = dict(DEFAULT_TOLERANCES if tolerances is None else tolerances)
    if set(limits) != set(DEFAULT_TOLERANCES) or any(not math.isfinite(v) or v <= 0 for v in limits.values()):
        raise ValueError('Invalid p=0 tolerance registration')
    rates = sorted({spec['drop_rate'] for spec in specs} | {0.0})
    outputs = {spec['name']: {} for spec in specs}
    report = {'schema_version': 1, 'seed': seed, 'source_scenes': scenes,
              'source_count': len(scenes), 'module_count': len(modules),
              'device': str(target), 'dtype': 'torch.float32',
              'mask_version': MASK_VERSION, 'lambda_convention': 'lambda_times_mean',
              'dense_svd_drop_rates': [0.0], 'svd_calls': 0, 'svd_seconds': 0.0,
              'ranks': list(ranks), 'lambdas': list(lambdas), 'tolerances': limits,
              'per_module': {}, 'precision_caveat': PRECISION_CAVEAT,
              'allow_cpu_for_tests': allow_cpu_for_tests}
    start = time.perf_counter()
    with _fp32_context(target):
        ta_outputs = ta_packages(sources, ranks=ranks, lambdas=lambdas, svd_device=str(target))
        for module in modules:
            first = sources[scenes[0]]['modules'][module]
            shape = (first['B'].shape[0], first['A'].shape[1])
            if max(ranks) > min(shape):
                raise ValueError('Audit rank exceeds module dimensions')
            merged = {p: torch.zeros(shape, device=target, dtype=torch.float32) for p in rates}
            effective = []
            module_diag = {'shape': list(shape), 'mask_seeds': {}, 'p0_truncated': {},
                           'candidates': {}, 'historical_ta': {}}
            for scene in scenes:
                values = sources[scene]['modules'][module]
                delta = (values['B'].to(target) @ values['A'].to(target)) * values['scale']
                effective.append(delta)
                uniform = mask_uniform(shape, seed=seed, source=scene, module=module).to(target)
                module_diag['mask_seeds'][scene] = mask_seed(seed, scene, module)
                for p in rates:
                    merged[p].add_(drop_and_rescale(delta, uniform, p), alpha=1.0 / len(scenes))
            independent_ta = torch.stack(effective).mean(0)
            module_diag['p0_dense_vs_independent_ta'] = matrix_error(merged[0.0], independent_ta)
            del effective, delta, uniform
            a = torch.cat([sources[s]['modules'][module]['A'].to(target) for s in scenes])
            b = torch.cat([sources[s]['modules'][module]['B'].to(target)
                           * (sources[s]['modules'][module]['scale'] / len(scenes)) for s in scenes], dim=1)
            thin = _factor_svd(a, b)
            module_diag['p0_dense_vs_thin_qr_untruncated'] = matrix_error(
                merged[0.0], (thin[0] * thin[1][None]) @ thin[2])
            dense_svd, seconds = _svd(merged[0.0], target, 'gesvd')
            report['svd_calls'] += 1
            report['svd_seconds'] += seconds
            module_diag['p0_singular_values_top18'] = dense_svd[1][:18].cpu().tolist()
            for value in lambdas:
                for rank in ranks:
                    if rank > thin[1].numel():
                        raise ValueError('Audit rank exceeds thin-QR factor dimensions')
                    fp32_dense = _balanced_reconstruction(dense_svd, rank, value, bf16=False)
                    fp32_thin = _balanced_reconstruction(thin, rank, value, bf16=False)
                    rounded_dense = _balanced_reconstruction(dense_svd, rank, value, bf16=True)
                    deployed_ta = _rebuild(ta_outputs[value][rank], module, target)
                    key = _comparison_key(value, rank)
                    module_diag['p0_truncated'][key] = {
                        'lambda_value': value, 'rank': rank,
                        'fp32_dense_svd_vs_thin_qr': matrix_error(fp32_dense, fp32_thin),
                        'bf16_dare_p0_vs_ta_packages': matrix_error(rounded_dense, deployed_ta),
                        'dare_p0_bf16_quantization': matrix_error(rounded_dense, fp32_dense),
                        'ta_bf16_quantization': matrix_error(deployed_ta, fp32_thin)}
                    old_name = _ta_name(value, rank)
                    if old_ta and old_name in old_ta:
                        old_matrix = _rebuild(old_ta[old_name], module, target)
                        module_diag['historical_ta'][old_name] = {
                            'p0_bf16_vs_saved_ta': matrix_error(rounded_dense, old_matrix),
                            'recomputed_ta_vs_saved_ta': matrix_error(deployed_ta, old_matrix)}
            for spec in specs:
                p, value, name = spec['drop_rate'], spec['lambda_value'], spec['name']
                matrix = merged[p] * value
                outputs[name][module] = matrix.cpu().contiguous().clone()
                info = {'drop_rate': p, 'lambda_value': value,
                        'matrix_frobenius': float(torch.linalg.vector_norm(matrix)),
                        'dense_bf16_rounding': matrix_error(matrix.bfloat16().float(), matrix),
                        'historical_low_rank': {}}
                for rank in ranks:
                    old_name = dare_config_id(p, value, rank)
                    if not old_dare or old_name not in old_dare:
                        continue
                    error = matrix_error(_rebuild(old_dare[old_name], module, target), matrix)
                    item = {'reconstruction': error}
                    if old_diagnostics:
                        previous = old_diagnostics['per_config_reconstruction'][old_name][module]
                        old_error = previous['deployment_relative_frobenius_to_merged']
                        item.update({'recorded_relative_frobenius': old_error,
                                     'relative_frobenius_difference': abs(error['relative_frobenius'] - old_error)})
                    info['historical_low_rank'][old_name] = item
                if p > 0 and old_diagnostics:
                    old_module = old_diagnostics['per_module'][module]['drop_rates'][str(p)]
                    previous_norm = old_module['matrix_frobenius'] * value
                    info['historical_matrix_frobenius'] = previous_norm
                    info['historical_matrix_norm_relative_difference'] = (
                        abs(info['matrix_frobenius'] - previous_norm) / max(previous_norm, 1e-30))
                module_diag['candidates'][name] = info
            report['per_module'][module] = module_diag
            del merged, independent_ta, a, b, thin, dense_svd, matrix
    report['elapsed_seconds'] = time.perf_counter() - start
    module_values = list(report['per_module'].values())
    report['max_errors'] = {
        'dense_relative': max(v['p0_dense_vs_independent_ta']['relative_frobenius'] for v in module_values),
        'thin_qr_untruncated_relative': max(v['p0_dense_vs_thin_qr_untruncated']['relative_frobenius']
                                          for v in module_values),
        'fp32_truncated_relative': max(c['fp32_dense_svd_vs_thin_qr']['relative_frobenius']
                                      for v in module_values for c in v['p0_truncated'].values()),
        'bf16_deployment_relative': max(c['bf16_dare_p0_vs_ta_packages']['relative_frobenius']
                                       for v in module_values for c in v['p0_truncated'].values())}
    report['checks'] = {key: report['max_errors'][key] <= bound for key, bound in limits.items()}
    report['checks']['thin_qr_untruncated_relative'] = (
        report['max_errors']['thin_qr_untruncated_relative'] <= limits['fp32_truncated_relative'])
    report['numerical_witness_passed'] = all(report['checks'].values())
    return outputs, report


class DenseDeltaSlot(nn.Module):
    """One untruncated FP32 additive update, with BF16 output when x is BF16."""

    def __init__(self, delta: torch.Tensor):
        super().__init__()
        if delta.ndim != 2 or delta.dtype != torch.float32 or not torch.isfinite(delta).all():
            raise ValueError('Dense slot requires a finite FP32 matrix')
        self.register_buffer('update', delta.detach().clone().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), self.update).to(x.dtype)


def _validate_dense(package: dict) -> None:
    if package.get('format_version') != 1 or package.get('kind') != 'dense_diagnostic_fp32':
        raise ValueError('Not a dense diagnostic package')
    if not isinstance(package.get('modules'), dict) or not package['modules']:
        raise ValueError('Dense package requires modules')
    for name, delta in package['modules'].items():
        if (not isinstance(name, str) or not isinstance(delta, torch.Tensor) or delta.ndim != 2
                or delta.device.type != 'cpu' or delta.dtype != torch.float32
                or not torch.isfinite(delta).all()):
            raise ValueError('Dense packages retain finite FP32 CPU matrices')


def save_dense_package(path: Path, modules: Mapping[str, torch.Tensor], metadata: dict) -> dict:
    package = {'format_version': 1, 'kind': 'dense_diagnostic_fp32',
               'modules': {k: v.detach().cpu().float().contiguous().clone() for k, v in modules.items()},
               'metadata': metadata}
    _validate_dense(package)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        torch.save(package, temporary)
        reloaded = torch.load(temporary, map_location='cpu', weights_only=True)
        _validate_dense(reloaded)
        errors = {name: matrix_error(reloaded['modules'][name], tensor)
                  for name, tensor in package['modules'].items()}
        if not all(value['exact_equal'] for value in errors.values()):
            raise ValueError('Dense serialization roundtrip changed matrices')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    payload = sum(x.numel() * x.element_size() for x in package['modules'].values())
    return {'path': str(path.resolve()), 'sha256': file_hash(path), 'file_bytes': path.stat().st_size,
            'parameter_payload_bytes': payload, 'roundtrip_per_module': errors,
            'stored_dtype': 'torch.float32', 'kind': package['kind']}


def load_dense_package(path: Path) -> dict:
    result = torch.load(path, map_location='cpu', weights_only=True)
    _validate_dense(result)
    return result


def install_dense(composed, package: dict, name: str = 'dense_diagnostic') -> None:
    _validate_dense(package)
    if set(package['modules']) != set(composed.modules):
        raise ValueError('Dense update must cover exactly all adapted modules')
    for key, delta in package['modules'].items():
        module = composed.modules[key]
        if tuple(delta.shape) != (module.out_features, module.in_features):
            raise ValueError(f'Dense shape mismatch: {key}')
        composed._add_slot(key, name, DenseDeltaSlot(delta))
    composed.set_gate(name, 1.0)


def _identity(campaign: Path, cfg: dict, seed: int, scenes: Sequence[str]) -> dict:
    from .common import context

    if seed not in cfg['crossner_seeds'] or str(seed) not in cfg['dense_candidates']:
        raise ValueError('Unregistered dense seed')
    source = Path(cfg['old_campaign']) / 'crossner' / f'seed_{seed}'
    return {**context(campaign, 'crossner', seed),
            'source_training_sha256': {scene: file_hash(source / scene / 'i8' / 'train_fp32.pt')
                                      for scene in sorted(scenes)},
            'dense_candidates': _specs(cfg['dense_candidates'][str(seed)]),
            'old_dare_selection_sha256': file_hash(Path(cfg['review_campaign']) / 'dare' / 'test_freeze.json'),
            'role': 'postreview_dev_diagnostic_not_test_or_storage_matched'}


def build_run(campaign: Path, cfg: dict, seed: int) -> dict:
    from .common import read, scene_data, write_once

    scenes = sorted(scene_data(cfg, 'crossner'))
    identity = _identity(campaign, cfg, seed, scenes)
    out = campaign / 'dense_diagnostics' / f'seed_{seed}'
    marker = out / 'build_complete.json'
    if marker.exists():
        result = read(marker)
        if result.get('identity') != identity or result.get('status') != 'complete':
            raise ValueError('Existing dense build has different identity')
        for record in result['candidates'].values():
            if file_hash(Path(record['path'])) != record['sha256']:
                raise ValueError('Saved dense package changed')
        if file_hash(out / 'p0_numerical_audit.json') != result['numerical_audit_sha256']:
            raise ValueError('Saved numerical audit changed')
        return result
    if list(out.glob('candidates/*/dense_fp32.pt')):
        raise ValueError('Partial dense build must be archived before retry')
    old_seed = Path(cfg['old_campaign']) / 'crossner' / f'seed_{seed}'
    review_seed = Path(cfg['review_campaign']) / 'dare' / f'seed_{seed}'
    selected = read(review_seed.parent / 'test_freeze.json')['seeds'][str(seed)]
    expected_grid = {(float(selected[str(r)]['config']['drop_rate']),
                      float(selected[str(r)]['config']['lambda_value'])) for r in (16, 18)} | {(0.0, 1.0)}
    if {(v['drop_rate'], v['lambda_value']) for v in identity['dense_candidates']} != expected_grid:
        raise ValueError('Dense grid must equal the old matched-rank dev-selected union plus TA lambda=1')
    old_dare_build = read(review_seed / 'build_complete.json')
    old_ta_build = read(old_seed / 'merges' / 'merge_manifest.json')
    if any(build['identity']['source_training_sha256'] != identity['source_training_sha256']
           for build in (old_dare_build, old_ta_build)):
        raise ValueError('Old TA/DARE builds did not use these source training packages')
    torch.cuda.init()
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sources = {scene: load_package(old_seed / scene / 'i8' / 'train_fp32.pt') for scene in scenes}
    if len(scenes) != 5 or any(len(p['modules']) != 32 for p in sources.values()):
        raise ValueError('Formal CrossNER diagnostics require 5 sources and 32 modules')
    if any(v['A'].shape[0] != 8 or v['scale'] != 2.0 for p in sources.values() for v in p['modules'].values()):
        raise ValueError('Source I8 must retain alpha=16 and rank=8')
    ta_paths = {_ta_name(v, r): old_seed / 'merges' / _ta_name(v, r) / 'deploy.pt'
                for v in LAMBDAS for r in RANKS}
    dare_paths = {dare_config_id(spec['drop_rate'], spec['lambda_value'], rank):
                  review_seed / dare_config_id(spec['drop_rate'], spec['lambda_value'], rank) / 'deploy.pt'
                  for spec in identity['dense_candidates'] if spec['drop_rate'] > 0 for rank in RANKS
                  if rank in (16, 18) or (spec['drop_rate'] == .5 and spec['lambda_value'] == 1.)}
    for name, path in ta_paths.items():
        if file_hash(path) != old_ta_build['candidates'][name]['deployment']['sha256']:
            raise ValueError('Historical TA package changed')
    for name, path in dare_paths.items():
        if file_hash(path) != old_dare_build['candidates'][name]['sha256']:
            raise ValueError('Historical DARE package changed')
    old_diagnostics_path = review_seed / 'build_diagnostics.json'
    previous = read(old_diagnostics_path)
    outputs, audit = build_dense_candidates(
        sources, identity['dense_candidates'], seed=seed, device='cuda:0',
        old_ta={name: load_package(path) for name, path in ta_paths.items()},
        old_dare={name: load_package(path) for name, path in dare_paths.items()},
        old_diagnostics=previous, tolerances=cfg.get('p0_tolerances'))
    audit['identity'] = identity
    audit['historical_input_sha256'] = {str(p.resolve()): file_hash(p)
                                       for p in [*ta_paths.values(), *dare_paths.values(), old_diagnostics_path]}
    atomic_json(out / 'p0_numerical_audit.json', audit)
    receipts = {}
    for spec in identity['dense_candidates']:
        name = spec['name']
        receipts[name] = save_dense_package(out / 'candidates' / name / 'dense_fp32.pt', outputs.pop(name),
                                           {'identity': identity, 'candidate': spec,
                                            'precision_caveat': PRECISION_CAVEAT})
        atomic_json(out / 'candidates' / name / 'deployment.json', receipts[name])
    result = {'status': 'complete', 'identity': identity, 'candidates': receipts,
              'numerical_audit_sha256': file_hash(out / 'p0_numerical_audit.json'),
              'numerical_witness_passed': audit['numerical_witness_passed'],
              'svd_calls': audit['svd_calls'], 'svd_seconds': audit['svd_seconds'],
              'precision': precision_settings(), 'precision_caveat': PRECISION_CAVEAT}
    write_once(marker, result)
    return result


def dev_run(campaign: Path, cfg: dict, seed: int) -> dict:
    from .common import read, scene_data, write_once

    scenes = scene_data(cfg, 'crossner')
    identity = _identity(campaign, cfg, seed, sorted(scenes))
    out = campaign / 'dense_diagnostics' / f'seed_{seed}'
    build = read(out / 'build_complete.json')
    if build.get('status') != 'complete' or build.get('identity') != identity:
        raise ValueError('Dense build missing or incompatible')
    expected_names = {spec['name'] for spec in identity['dense_candidates']}
    if set(build['candidates']) != expected_names:
        raise ValueError('Dense build candidate coverage differs')
    for record in build['candidates'].values():
        if file_hash(Path(record['path'])) != record['sha256']:
            raise ValueError('Dense package changed after build')
    if file_hash(out / 'p0_numerical_audit.json') != build['numerical_audit_sha256']:
        raise ValueError('Dense numerical audit changed after build')
    # The entire dev matrix is fixed before any generation; no held-out selection.
    freeze = {'identity': identity, 'split': 'val', 'candidate_names': sorted(expected_names),
              'deployment_sha256': {name: row['sha256'] for name, row in build['candidates'].items()},
              'example_ids': {scene: [e.example_id for e in scenes[scene]['val']] for scene in sorted(scenes)},
              'selection_rule': 'old_r16_r18_dev_selected_p_lambda_union_plus_p0_ta_no_new_selection'}
    write_once(out / 'dev_freeze.json', freeze)
    marker = out / 'dev_complete.json'
    if marker.exists():
        existing = read(marker)
        if existing.get('identity') != identity or existing.get('status') != 'complete':
            raise ValueError('Dense dev completion identity differs')
        for path, digest in existing['metric_sha256'].items():
            if file_hash(Path(path)) != digest:
                raise ValueError('Dense dev metric changed after completion')
        if file_hash(out / 'dev_results.json') != existing['dev_results_sha256']:
            raise ValueError('Dense dev aggregate changed after completion')
        return existing
    torch.cuda.init()
    torch.cuda.set_device(0)
    model = build_model(cfg['model_path'])
    results, metric_files = {}, {}
    start = time.perf_counter()
    for spec in identity['dense_candidates']:
        name = spec['name']
        path = Path(build['candidates'][name]['path'])
        if file_hash(path) != build['candidates'][name]['sha256']:
            raise ValueError('Dense package changed before development evaluation')
        package = load_dense_package(path)
        if package['metadata']['identity'] != identity or package['metadata']['candidate'] != spec:
            raise ValueError('Dense serialized identity differs')
        clear_slots(model)
        install_dense(model, package)
        del package
        per_scene = {}
        for scene in sorted(scenes):
            output = out / 'candidates' / name / scene / 'val'
            per_scene[scene] = evaluate(
                model, scenes[scene]['val'], scenes[scene]['types'], output,
                batch_size=cfg['eval_batch'], max_length=cfg['max_length'],
                max_new_tokens=cfg['max_new_tokens'], identity={
                    **identity, 'scene': scene, 'candidate': name, 'split': 'val',
                    'deployment_sha256': build['candidates'][name]['sha256'],
                    'dense_forward': 'FP32_linear_then_cast_to_input_dtype_no_base_fusion'})
            metric_files[str((output / 'metrics.json').resolve())] = file_hash(output / 'metrics.json')
        results[name] = {'config': spec, 'per_scene': per_scene,
                         'macro_entity_f1': mean(v['entity_set']['f1'] for v in per_scene.values()),
                         'macro_span_f1': mean(v['span_multiset']['f1'] for v in per_scene.values())}
        atomic_json(out / 'dev_results.json', {'identity': identity, 'candidates': results,
                    'complete': len(results) == len(expected_names), 'precision_caveat': PRECISION_CAVEAT})
        print(f'Dense dev seed={seed} candidate={name} complete', flush=True)
    result = {'status': 'complete', 'identity': identity, 'candidates': len(results),
              'samples': sum(v['samples'] for result in results.values() for v in result['per_scene'].values()),
              'elapsed_seconds': time.perf_counter() - start, 'metric_sha256': metric_files,
              'dev_results_sha256': file_hash(out / 'dev_results.json'),
              'precision': precision_settings(), 'precision_caveat': PRECISION_CAVEAT}
    write_once(marker, result)
    return result
