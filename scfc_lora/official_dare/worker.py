"""Build with pinned MergeLM; evaluate untruncated updates on frozen CrossNER dev."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from statistics import mean

import torch

from scfc_lora.official_dare.bridge import load_official, merge_deltas
from scfc_lora.review_followup.dense import install_dense, load_dense_package, save_dense_package
from scfc_lora.review_supplement.common import read, write_once
from scfc_lora.supplement.data import load_scene_manifest
from scfc_lora.supplement.packages import load_package
from scfc_lora.supplement.runtime import (
    build_model, clear_slots, evaluate, file_hash, require_frozen,
)


def configuration(campaign: Path) -> dict:
    require_frozen(campaign)
    cfg = read(campaign / 'protocol.json')
    load_official(Path(cfg['upstream_path']), cfg['upstream_commit'])
    return cfg


def identity(campaign: Path, cfg: dict, seed: int) -> dict:
    if seed not in cfg['seeds']:
        raise ValueError('Unregistered training seed')
    return {'protocol_sha256': file_hash(campaign / 'protocol.json'), 'seed': seed,
            'dataset': 'crossner', 'experiment_id': cfg['experiment_id'],
            'upstream_commit': cfg['upstream_commit'], 'mask_seed': cfg['mask_seed']}


@torch.no_grad()
def build(campaign: Path, cfg: dict, seed: int) -> dict:
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ctx = identity(campaign, cfg, seed)
    directory = campaign / f'seed_{seed}'
    sources = []
    for scene in cfg['scene_order']:
        path = Path(cfg['old_campaign']) / 'crossner' / f'seed_{seed}' / scene / 'i8/train_fp32.pt'
        package = load_package(path)
        sources.append({name: (values['B'].float() @ values['A'].float()) * values['scale']
                        for name, values in sorted(package['modules'].items())})
    records, audits = {}, {}
    started = time.perf_counter()
    for candidate in cfg['candidates'][str(seed)]:
        name = candidate['name']
        path = directory / 'packages' / f'{name}.pt'
        audit_path = directory / 'numerical_audits' / f'{name}.json'
        record_path = directory / 'packages' / f'{name}.json'
        if record_path.exists():
            record = read(record_path)
            if file_hash(path) != record['sha256'] or file_hash(audit_path) != record['audit_sha256']:
                raise ValueError('Previously built official candidate changed')
            if load_dense_package(path)['metadata'] != {'identity': ctx, 'candidate': candidate}:
                raise ValueError('Candidate package metadata differs')
        else:
            merged, audit = merge_deltas(
                sources, p=candidate['drop_rate'], lambda_mean=candidate['lambda_mean'],
                mask_seed=cfg['mask_seed'], upstream_path=Path(cfg['upstream_path']),
                expected_commit=cfg['upstream_commit'])
            audit.update(identity=ctx, candidate=candidate, scene_order=cfg['scene_order'])
            write_once(audit_path, audit)
            record = save_dense_package(path, merged, {'identity': ctx, 'candidate': candidate})
            record['audit_sha256'] = file_hash(audit_path)
            write_once(record_path, record)
            del merged
            gc.collect()
        records[name] = record
        audits[name] = {'path': str(audit_path.resolve()), 'sha256': file_hash(audit_path)}
        print(json.dumps({'event': 'official_candidate_built', 'seed': seed, 'candidate': name}), flush=True)
    marker = directory / 'build_complete.json'
    result = {'status': 'complete', 'identity': ctx, 'packages': records, 'numerical_audits': audits,
              'elapsed_seconds': time.perf_counter() - started}
    if marker.exists():
        old = read(marker)
        if old['identity'] != ctx or old['packages'] != records or old['numerical_audits'] != audits:
            raise ValueError('Build completion differs')
        return old
    write_once(marker, result)
    return result


def dev(campaign: Path, cfg: dict, seed: int, candidate_name: str) -> dict:
    ctx = identity(campaign, cfg, seed)
    choices = {row['name']: row for row in cfg['candidates'][str(seed)]}
    if candidate_name not in choices:
        raise ValueError('Unregistered candidate')
    record = read(campaign / f'seed_{seed}' / 'build_complete.json')
    if record['identity'] != ctx or record['status'] != 'complete':
        raise ValueError('Build is not complete')
    package_record = record['packages'][candidate_name]
    path = Path(package_record['path'])
    if file_hash(path) != package_record['sha256']:
        raise ValueError('Official package changed before evaluation')
    audit_record = record['numerical_audits'][candidate_name]
    if file_hash(Path(audit_record['path'])) != audit_record['sha256']:
        raise ValueError('Official numerical audit changed')
    ctx.update(candidate=candidate_name, deployment_sha256=package_record['sha256'], split='val')
    directory = campaign / f'seed_{seed}' / 'candidates' / candidate_name
    torch.cuda.init()
    torch.cuda.set_device(0)
    cap_mib = int(os.environ.get('SCFC_CUDA_PEAK_MIB', cfg['worker_peak_mib']))
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap_mib * 2**20 / total), 0)
    model = build_model(cfg['model_path'])
    clear_slots(model)
    package = load_dense_package(path)
    if package['metadata'] != {'identity': identity(campaign, cfg, seed), 'candidate': choices[candidate_name]}:
        raise ValueError('Wrong serialized candidate')
    install_dense(model, package, name='official_mergelm_dense')
    del package
    scenes = load_scene_manifest(Path(cfg['old_campaign']) / 'm0_data/crossner_manifest.json')
    metrics = {}
    for scene in cfg['scene_order']:
        output = directory / scene / 'val'
        metrics[scene] = evaluate(
            model, scenes[scene]['val'], scenes[scene]['types'], output,
            batch_size=cfg['eval_batch'], max_length=cfg['max_length'],
            max_new_tokens=cfg['max_new_tokens'], identity={**ctx, 'scene': scene})
    result = {'status': 'complete', 'identity': ctx,
              'macro_entity_f1': mean(x['entity_set']['f1'] for x in metrics.values()),
              'macro_span_f1': mean(x['span_multiset']['f1'] for x in metrics.values()),
              'samples': sum(x['samples'] for x in metrics.values()),
              'metrics_sha256': {str((directory / s / 'val/metrics.json').resolve()):
                                 file_hash(directory / s / 'val/metrics.json') for s in metrics}}
    write_once(directory / 'dev_complete.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--stage', choices=['build', 'dev'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--candidate')
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    cfg = configuration(campaign)
    result = build(campaign, cfg, args.seed) if args.stage == 'build' else dev(campaign, cfg, args.seed, args.candidate)
    print(json.dumps({'status': result['status'], 'seed': args.seed, 'stage': args.stage}), flush=True)


if __name__ == '__main__':
    main()
