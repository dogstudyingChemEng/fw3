"""GPU workers for fixed rank sweeps, DARE and explicitly frozen cache gaps."""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from statistics import mean

import torch

from scfc_lora.supplement.packages import install_lora, load_package, save_package
from scfc_lora.supplement.run import candidate_paths, install_candidate, train_candidate
from scfc_lora.supplement.runtime import (atomic_json, build_model, clear_slots, evaluate,
                                        file_hash, precision_settings)
from .common import check_seed, completion, configuration, context, read, scene_data, write_once


def evaluate_package(model, paths, examples, types, output, cfg, identity):
    return evaluate(model, examples, types, output, batch_size=cfg['eval_batch'],
                    max_length=cfg['max_length'], max_new_tokens=cfg['max_new_tokens'],
                    identity={**identity, 'files': {str(p.resolve()): file_hash(p) for p in paths}})


def rank_train(campaign, cfg, dataset, seed, rank):
    if rank not in cfg['rank_sweep'][dataset]:
        raise ValueError('Rank outside registered scan')
    scenes = scene_data(cfg, dataset)
    seed_dir = campaign / 'rank_sweep' / dataset / f'seed_{seed}'
    model = build_model(cfg['model_path'])
    for scene in sorted(scenes):
        train_candidate(model, seed_dir, scene, f'i{rank}', scenes, cfg, dataset, seed)
    identity = dict(context(campaign, dataset, seed), rank=rank)
    return completion(seed_dir / f'i{rank}_train_complete.json', identity,
                      models=len(scenes), steps=len(scenes) * cfg[f'{dataset}_steps'],
                      deployment_sha256={scene: file_hash(seed_dir / scene / f'i{rank}' / 'deploy.pt')
                                         for scene in sorted(scenes)})


def rank_test(campaign, cfg, dataset, seed, rank):
    if rank not in cfg['rank_sweep'][dataset]:
        raise ValueError('Rank outside registered scan')
    scenes = scene_data(cfg, dataset)
    seed_dir = campaign / 'rank_sweep' / dataset / f'seed_{seed}'
    trained = read(seed_dir / f'i{rank}_train_complete.json')
    identity = dict(context(campaign, dataset, seed), rank=rank)
    if trained['status'] != 'complete' or trained['identity'] != identity:
        raise ValueError('Rank training incomplete or incompatible')
    packages = {scene: seed_dir / scene / f'i{rank}' / 'deploy.pt' for scene in sorted(scenes)}
    freeze = {'identity': identity, 'selection': 'fixed_rank_final_checkpoint_no_dev_selection',
              'files': {scene: {'path': str(path.resolve()), 'sha256': file_hash(path),
                               'example_ids': [e.example_id for e in scenes[scene]['test']]}
                        for scene, path in packages.items()}}
    if any(row['sha256'] != trained['deployment_sha256'][scene] for scene, row in freeze['files'].items()):
        raise ValueError('Rank deployment changed after training receipt')
    write_once(seed_dir / f'i{rank}_test_freeze.json', freeze)
    model = build_model(cfg['model_path'])
    results = {}
    for scene, path in packages.items():
        clear_slots(model)
        install_lora(model, 'adapter', load_package(path))
        results[scene] = evaluate_package(model, [path], scenes[scene]['test'], scenes[scene]['types'],
            seed_dir / scene / f'i{rank}' / 'test', cfg,
            dict(identity, scene=scene, candidate=f'i{rank}', split='test'))
    return completion(seed_dir / f'i{rank}_test_complete.json', identity,
                      samples=sum(r['samples'] for r in results.values()), per_scene=results)


def dare_build(campaign, cfg, seed):
    from .dare import dare_packages, dare_config_id, default_dare_configs
    old_seed = Path(cfg['old_campaign']) / 'crossner' / f'seed_{seed}'
    out = campaign / 'dare' / f'seed_{seed}'
    if cfg['dare_drop_rates'] != [.1, .3, .5, .7] or cfg['dare_lambdas'] != [.5, 1, 2] or cfg['dare_output_ranks'] != [8, 16, 18]:
        raise ValueError('DARE implementation grid differs from frozen protocol')
    sources = {scene: load_package(old_seed / scene / 'i8' / 'train_fp32.pt')
               for scene in sorted(scene_data(cfg, 'crossner'))}
    source_files = {scene: file_hash(old_seed / scene / 'i8' / 'train_fp32.pt') for scene in sources}
    identity = dict(context(campaign, 'crossner', seed), source_training_sha256=source_files)
    marker = out / 'build_complete.json'
    if marker.exists():
        existing = read(marker)
        if (existing['identity'] != identity or existing.get('status') != 'complete'
            or set(existing['candidates']) != {dare_config_id(**v) for v in default_dare_configs(cfg['b1_mode'])}
            or existing['diagnostics']['svd_calls'] != 128):
            raise ValueError('DARE source identity or completion differs')
        for record in existing['candidates'].values():
            if file_hash(Path(record['path'])) != record['sha256']:
                raise ValueError('DARE saved package changed')
        return existing
    if list(out.glob('*/deploy.pt')):
        raise ValueError('Incomplete DARE build requires explicit attempt archival before recomputation')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    packages, diagnostics = dare_packages(sources, seed=seed, svd_device='cuda:0',
                                          configs=default_dare_configs(cfg['b1_mode']))
    receipts = {}
    for name, package in packages.items():
        package['metadata']['campaign_identity'] = identity
        receipts[name] = save_package(package, out / name / 'deploy.pt')
        atomic_json(out / name / 'deployment.json', receipts[name])
    atomic_json(out / 'build_diagnostics.json', diagnostics)
    return completion(marker, identity, candidates=receipts,
                      elapsed_seconds=time.perf_counter() - start, diagnostics=diagnostics,
                      precision=precision_settings())


def dare_eval(campaign, cfg, seed, split):
    from .dare import dare_config_id, default_dare_configs
    out = campaign / 'dare' / f'seed_{seed}'
    build = read(out / 'build_complete.json')
    old_seed = Path(cfg['old_campaign']) / 'crossner' / f'seed_{seed}'
    expected_identity = dict(context(campaign, 'crossner', seed), source_training_sha256={
        scene: file_hash(old_seed / scene / 'i8' / 'train_fp32.pt')
        for scene in sorted(scene_data(cfg, 'crossner'))})
    if build['status'] != 'complete' or build['identity'] != expected_identity:
        raise ValueError('DARE build incomplete or identity mismatch')
    if split == 'val':
        specs = [v for v in default_dare_configs(cfg['b1_mode'])
                 if cfg['b1_mode'] == 'full' or v['rank'] != 8]
        names = [dare_config_id(**spec) for spec in specs]
    else:
        frozen = read(campaign / 'dare' / 'test_freeze.json')
        if frozen['protocol_sha256'] != file_hash(campaign / 'protocol.json'):
            raise ValueError('DARE test freeze protocol mismatch')
        selected = frozen['seeds'][str(seed)]
        if set(selected) != {'8', '16', '18'} or any(
            v['candidate'] != dare_config_id(**v['config']) or int(r) != v['config']['rank']
            for r, v in selected.items()):
            raise ValueError('DARE frozen rank/config mismatch')
        names = [v['candidate'] for v in selected.values()]
        if len(set(names)) != 3:
            raise ValueError('DARE needs one selection for each of three output ranks')
    scenes = scene_data(cfg, 'crossner')
    model = build_model(cfg['model_path'])
    results = {}
    identity = context(campaign, 'crossner', seed)
    for name in names:
        path = out / name / 'deploy.pt'
        if file_hash(path) != build['candidates'][name]['sha256']:
            raise ValueError('DARE checkpoint changed')
        if split == 'test' and frozen['deployment_sha256'][str(path.resolve())] != file_hash(path):
            raise ValueError('DARE selected test package changed')
        clear_slots(model)
        package = load_package(path)
        if package['metadata']['campaign_identity'] != expected_identity:
            raise ValueError('DARE package metadata identity mismatch')
        install_lora(model, 'adapter', package)
        per_scene = {}
        for scene in sorted(scenes):
            per_scene[scene] = evaluate_package(model, [path], scenes[scene][split], scenes[scene]['types'],
                out / name / scene / split, cfg, dict(identity, scene=scene, candidate=name, split=split))
        results[name] = {'per_scene': per_scene,
                         'macro_entity_f1': mean(v['entity_set']['f1'] for v in per_scene.values()),
                         'macro_span_f1': mean(v['span_multiset']['f1'] for v in per_scene.values())}
        atomic_json(out / f'{split}_results.json', {'identity': identity, 'candidates': results,
                                                  'complete': len(results) == len(names)})
        print(f'DARE {split} seed={seed} candidate={name} completed', flush=True)
    return completion(out / f'{split}_complete.json', identity,
                      samples=sum(sum(v['samples'] for v in c['per_scene'].values()) for c in results.values()),
                      candidates=len(results))


def gap_test(campaign, cfg, dataset, seed):
    frozen = read(campaign / 'counterfactual' / 'test_freeze.json')
    if frozen['protocol_sha256'] != file_hash(campaign / 'protocol.json'):
        raise ValueError('Counterfactual test freeze mismatch')
    units = [r for r in frozen['missing_units'] if r['dataset'] == dataset and r['seed'] == seed]
    if not units:
        raise ValueError('No registered cache gaps for this worker')
    scenes = scene_data(cfg, dataset)
    old_seed = Path(cfg['old_campaign']) / dataset / f'seed_{seed}'
    model = build_model(cfg['model_path'])
    results = {}
    for unit in units:
        scene, candidate = unit['scene'], unit['candidate']
        paths = candidate_paths(old_seed, scene, candidate)
        if {str(p.resolve()): file_hash(p) for p in paths} != unit['deployment_sha256']:
            raise ValueError('Gap source package identity mismatch')
        install_candidate(model, old_seed, scene, candidate)
        output = campaign / 'postreview_predictions' / dataset / f'seed_{seed}' / scene / candidate / 'test'
        results[f'{scene}/{candidate}'] = evaluate_package(model, paths, scenes[scene]['test'],
            scenes[scene]['types'], output, cfg,
            dict(context(campaign, dataset, seed), scene=scene, candidate=candidate, split='test',
                 selection='frozen_postreview_counterfactual'))
    return completion(campaign / 'postreview_predictions' / dataset / f'seed_{seed}' / 'test_complete.json',
                      context(campaign, dataset, seed), samples=sum(v['samples'] for v in results.values()),
                      units=list(results))


def preflight(campaign, cfg):
    from .dare import gpu_svd_preflight
    diagnostics = gpu_svd_preflight(device='cuda:0', seed=20261202)
    atomic_json(campaign / 'preflight' / 'svd_gpu.json', diagnostics)
    gc.collect()
    torch.cuda.empty_cache()
    model = build_model(cfg['model_path'])
    scenes = scene_data(cfg, 'crossner')
    subset = {'ai': dict(scenes['ai'], train=scenes['ai']['train'][:8])}
    directory = campaign / 'preflight' / 'smoke'
    start = time.perf_counter()
    train_candidate(model, directory, 'ai', 'i2', subset, cfg, 'crossner', 13, steps=2)
    clear_slots(model)
    path = directory / 'ai' / 'i2' / 'deploy.pt'
    install_lora(model, 'adapter', load_package(path))
    metrics = evaluate_package(model, [path], scenes['ai']['val'], scenes['ai']['types'],
        directory / 'ai' / 'i2' / 'smoke_val', cfg,
        {'scope': 'engineering_only', 'seed': 13, 'candidate': 'two_step_i2'})
    return completion(campaign / 'preflight' / 'gpu_complete.json', {'scope': 'engineering_only'},
                      elapsed_seconds=time.perf_counter() - start, train=read(directory / 'ai' / 'i2' / 'train_metrics.json'),
                      generation=metrics, svd=diagnostics, precision=precision_settings())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--stage', choices=['preflight', 'rank-train', 'rank-test', 'dare-build',
                                          'dare-dev', 'dare-test', 'gap-test'], required=True)
    parser.add_argument('--dataset', choices=['crossner', 'fewnerd'], default='crossner')
    parser.add_argument('--seed', type=int, default=13)
    parser.add_argument('--rank', type=int)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    cfg = configuration(campaign, preflight=args.stage == 'preflight')
    check_seed(cfg, args.dataset, args.seed)
    if args.stage.startswith('dare-') and args.dataset != 'crossner':
        raise ValueError('DARE is registered only for CrossNER')
    if args.stage == 'preflight':
        result = preflight(campaign, cfg)
    elif args.stage in {'rank-train', 'rank-test'}:
        result = (rank_train if args.stage == 'rank-train' else rank_test)(
            campaign, cfg, args.dataset, args.seed, args.rank)
    elif args.stage == 'dare-build':
        result = dare_build(campaign, cfg, args.seed)
    elif args.stage in {'dare-dev', 'dare-test'}:
        result = dare_eval(campaign, cfg, args.seed, 'val' if args.stage == 'dare-dev' else 'test')
    else:
        result = gap_test(campaign, cfg, args.dataset, args.seed)
    print(result.get('status', 'done'), flush=True)


if __name__ == '__main__':
    main()
