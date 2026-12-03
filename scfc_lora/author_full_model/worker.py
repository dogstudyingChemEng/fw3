"""Unmodified author DARE on real full models, with the existing CrossNER evaluator."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import time
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from scfc_lora.author_full_model.core import (
    convert_lora, load_base, load_full_overlay, merge_full_models, move_for_inference,
    save_full_overlay, single_full_model,
)
from scfc_lora.review_supplement.common import read, write_once
from scfc_lora.supplement.data import load_scene_manifest
from scfc_lora.supplement.packages import load_package
from scfc_lora.supplement.runtime import evaluate, file_hash, require_frozen


def settings():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def progress(event, **fields):
    print(json.dumps({'event': event, 'time_unix': time.time(), **fields}), flush=True)


def context(campaign, seed, *, preflight=False):
    config_path = campaign / ('protocol_draft.json' if preflight else 'protocol.json')
    cfg = read(config_path)
    if not preflight:
        require_frozen(campaign)
    if seed not in cfg['seeds']:
        raise ValueError('Unknown training seed')
    return cfg, {'protocol_sha256': file_hash(config_path), 'seed': seed,
                 'upstream_commit': cfg['upstream_commit'], 'experiment_id': cfg['experiment_id']}


def specs(cfg):
    return ([{'name': f'i8_{s}', 'kind': 'single', 'p': 0.0, 'scene': s} for s in cfg['scene_order']]
            + [{'name': f'single_p0p9_{s}', 'kind': 'single', 'p': 0.9, 'scene': s} for s in cfg['scene_order']]
            + [{'name': m['name'], 'kind': 'merge', 'p': m['p']} for m in cfg['methods'] if m['kind'] == 'merge'])


def upstream_args(cfg):
    return {'upstream_path': Path(cfg['upstream_path']), 'commit': cfg['upstream_commit'], 'mask_seed': 0}


def source_package(cfg, seed, scene):
    return load_package(Path(cfg['old_campaign']) / 'crossner' / f'seed_{seed}' / scene / 'i8/train_fp32.pt')


def build(campaign, seed):
    cfg, identity = context(campaign, seed)
    settings()
    progress('load_base_started', stage='build', seed=seed)
    pristine = load_base(cfg['model_path'])
    progress('load_base_complete', stage='build', seed=seed)
    directory = campaign / f'seed_{seed}'
    overlays, audits = {}, {}
    for spec in specs(cfg):
        path = directory / 'overlays' / f'{spec["name"]}.pt'
        record_path = path.with_suffix('.json')
        audit_path = directory / 'audits' / f'{spec["name"]}.json'
        if record_path.exists():
            record = read(record_path)
            if file_hash(path) != record['sha256'] or file_hash(audit_path) != record['audit_sha256']:
                raise ValueError('Built overlay/audit changed')
        else:
            progress('convert_started', stage='build', seed=seed, candidate=spec['name'])
            if spec['kind'] == 'single':
                source = convert_lora(pristine, source_package(cfg, seed, spec['scene']))
                progress('official_started', stage='build', seed=seed, candidate=spec['name'])
                model, audit = single_full_model(copy.deepcopy(pristine), source, spec['p'], **upstream_args(cfg))
                del source
            else:
                sources = [convert_lora(pristine, source_package(cfg, seed, scene)) for scene in cfg['scene_order']]
                progress('official_started', stage='build', seed=seed, candidate=spec['name'])
                model, audit = merge_full_models(copy.deepcopy(pristine), sources, spec['p'], **upstream_args(cfg))
                del sources
            audit.update(identity=identity, candidate=spec, scene_order=cfg['scene_order'])
            write_once(audit_path, audit)
            progress('save_overlay_started', stage='build', seed=seed, candidate=spec['name'])
            record = save_full_overlay(model, pristine, path, {'identity': identity, 'candidate': spec}, disk_margin_bytes=8 * 2**30)
            record['audit_sha256'] = file_hash(audit_path)
            write_once(record_path, record)
            del model
            gc.collect()
        overlays[spec['name']] = record
        audits[spec['name']] = {'path': str(audit_path.resolve()), 'sha256': file_hash(audit_path)}
        print(json.dumps({'event': 'full_model_built', 'seed': seed, 'candidate': spec['name']}), flush=True)
    record = {'status': 'complete', 'identity': identity, 'overlays': overlays, 'audits': audits}
    write_once(directory / 'build_complete.json', record)
    return record


def inference_model(base, path, cfg, dtype):
    progress('inference_overlay_load_started', overlay=str(path), dtype=dtype)
    model = load_full_overlay(base, path)
    model.eval().requires_grad_(False)
    progress('inference_move_started', overlay=str(path), dtype=dtype)
    move_for_inference(model, device='cuda:0', dtype=getattr(torch, dtype))
    # Plain Hugging Face model: no ComposedLinear, LoRA slot, or additive delta wrapper.
    if any(type(m).__name__ in {'ComposedLinear', 'LoRASlot', 'DenseDeltaSlot', 'BasisSlot'} for m in model.modules()):
        raise ValueError('Custom inference module leaked into full-model evaluation')
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_path'], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    progress('inference_model_ready', overlay=str(path), dtype=dtype)
    return SimpleNamespace(model=model, tokenizer=tokenizer, device=torch.device('cuda:0'))


def gpu_setup(cfg, dtype):
    settings()
    torch.cuda.init()
    torch.cuda.set_device(0)
    peak = int(os.environ.get('SCFC_CUDA_PEAK_MIB', cfg['peak_mib'][dtype]))
    torch.cuda.set_per_process_memory_fraction(min(1., peak * 2**20 / torch.cuda.get_device_properties(0).total_memory), 0)


def dev(campaign, seed, dtype, method):
    cfg, identity = context(campaign, seed)
    if dtype not in cfg['dtypes'] or method not in {m['name'] for m in cfg['methods']}:
        raise ValueError('Unknown registered evaluation')
    build_record = read(campaign / f'seed_{seed}' / 'build_complete.json')
    if build_record['status'] != 'complete' or build_record['identity'] != identity:
        raise ValueError('Full-model build incomplete/incompatible')
    identity.update(dtype=dtype, method=method, split='val')
    data = load_scene_manifest(Path(cfg['old_campaign']) / 'm0_data/crossner_manifest.json')
    gpu_setup(cfg, dtype)
    progress('load_base_started', stage='dev', seed=seed, dtype=dtype, method=method)
    pristine = load_base(cfg['model_path'])
    progress('load_base_complete', stage='dev', seed=seed, dtype=dtype, method=method)
    output = campaign / f'seed_{seed}' / dtype / method
    metrics, per_scene = {}, {}
    composed, loaded = None, None
    for scene in cfg['scene_order']:
        name = f'i8_{scene}' if method == 'i8_full' else (
            f'single_p0p9_{scene}' if method == 'single_dare_p0p9' else method)
        overlay = build_record['overlays'][name]
        if file_hash(Path(overlay['path'])) != overlay['sha256']:
            raise ValueError('Full-model overlay changed')
        if loaded != name:
            if composed is not None:
                del composed
                gc.collect()
                torch.cuda.empty_cache()
            composed = inference_model(pristine, Path(overlay['path']), cfg, dtype)
            loaded = name
        unit = output / scene / 'val'
        progress('evaluate_started', stage='dev', seed=seed, dtype=dtype, method=method, scene=scene)
        metrics[scene] = evaluate(composed, data[scene]['val'], data[scene]['types'], unit,
            batch_size=cfg['eval_batch'], max_length=cfg['max_length'], max_new_tokens=cfg['max_new_tokens'],
            identity={**identity, 'scene': scene, 'deployment_sha256': overlay['sha256'], 'model_representation': 'full_hf_absolute_weights'})
        per_scene[scene] = {'overlay_name': name, 'overlay_sha256': overlay['sha256']}
    record = {'status': 'complete', 'identity': identity, 'per_scene': per_scene,
              'samples': sum(x['samples'] for x in metrics.values()),
              'macro_entity_f1': mean(x['entity_set']['f1'] for x in metrics.values()),
              'macro_span_f1': mean(x['span_multiset']['f1'] for x in metrics.values()),
              'metrics_sha256': {str((output / s / 'val/metrics.json').resolve()): file_hash(output / s / 'val/metrics.json') for s in metrics}}
    write_once(output / 'dev_complete.json', record)
    return record


def smoke(campaign):
    cfg, identity = context(campaign, 13, preflight=True)
    settings()
    directory = campaign / 'preflight'
    progress('load_base_started', stage='smoke', seed=13)
    pristine = load_base(cfg['model_path'])
    progress('convert_started', stage='smoke', seed=13, scene='ai')
    source = convert_lora(pristine, source_package(cfg, 13, 'ai'))
    progress('official_started', stage='smoke', seed=13, scene='ai')
    model, audit = single_full_model(copy.deepcopy(pristine), source, 0., **upstream_args(cfg))
    write_once(directory / 'official_single_audit.json', audit)
    path = directory / 'full_i8_ai.pt'
    progress('save_overlay_started', stage='smoke', seed=13, scene='ai')
    package = save_full_overlay(model, pristine, path, {'identity': identity, 'engineering_only': True})
    del model, source
    gc.collect()
    scenes = load_scene_manifest(Path(cfg['old_campaign']) / 'm0_data/crossner_manifest.json')
    metrics = {}
    for dtype in cfg['dtypes']:
        gpu_setup(cfg, dtype)
        model = inference_model(pristine, path, cfg, dtype)
        progress('evaluate_started', stage='smoke', seed=13, dtype=dtype, scene='ai')
        metrics[dtype] = evaluate(model, scenes['ai']['val'][:256], scenes['ai']['types'], directory / dtype,
            batch_size=cfg['eval_batch'], max_length=cfg['max_length'], max_new_tokens=cfg['max_new_tokens'],
            identity={**identity, 'engineering_only': True, 'dtype': dtype, 'deployment_sha256': package['sha256']})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    record = {'status': 'complete', 'identity': identity, 'package': package, 'metrics': metrics,
              'scope': 'engineering full-model conversion/reload and one 256-sample batch per dtype; not formal results'}
    write_once(directory / 'gpu_smoke.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--stage', choices=['build', 'dev', 'smoke'], required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--dtype')
    parser.add_argument('--method')
    args = parser.parse_args()
    c = args.campaign.resolve()
    result = smoke(c) if args.stage == 'smoke' else (build(c, args.seed) if args.stage == 'build' else dev(c, args.seed, args.dtype, args.method))
    print(json.dumps({'status': result['status'], 'stage': args.stage}), flush=True)


if __name__ == '__main__':
    main()
