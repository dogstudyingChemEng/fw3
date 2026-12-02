"""CPU preparation, immutable selection freezes and analysis for review additions."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

from scfc_lora.supplement.packages import deployment_receipt, load_package
from scfc_lora.supplement.run import candidate_paths
from scfc_lora.supplement.runtime import atomic_json, file_hash, require_frozen
from .common import ROOT, configuration, context, now, read, scene_data, write_once


def verify_hashes(hashes):
    for filename, expected in hashes.items():
        if file_hash(Path(filename)) != expected:
            raise ValueError(f'Input hash mismatch: {filename}')
    return len(hashes)


def prepare(campaign):
    from .analysis import build_analysis_decisions, build_cache_coverage, old_policy_ledger
    cfg = configuration(campaign, preflight=True)
    old = Path(cfg['old_campaign'])
    require_frozen(old)
    planning = campaign / 'planning'
    manifest = read(planning / f"INPUT_MANIFEST_{cfg['plan_version']}.json")
    hashes = dict(manifest['planning_source_sha256'])
    hashes.update({r['path']: r['sha256'] for r in manifest['original_inputs']})
    for dataset in ('crossner', 'fewnerd'):
        hashes.update(read(old / dataset / 'test_freeze.json')['deployment_file_sha256'])
    verify_hashes(hashes)
    frozen = read(old / 'crossner' / 'test_freeze.json')
    rows, sources = [], {}
    for seed in cfg['crossner_seeds']:
        path = old / 'crossner' / f'seed_{seed}' / 'merges' / 'merge_dev_results.json'
        dev = read(path)
        hashes[str(path)] = file_hash(path)
        for scene in sorted(scene_data(cfg, 'crossner')):
            weight = old / 'crossner' / f'seed_{seed}' / scene / 'i8' / 'train_fp32.pt'
            expected = dev['identity']['source_training_sha256'][scene]
            verify_hashes({str(weight): expected})
            package = load_package(weight)
            if any(v['A'].shape[0] != 8 or v['B'].shape[1] != 8 for v in package['modules'].values()):
                raise ValueError('Reused source is not I8')
            sources[str(weight)] = expected
        for rank in (8, 16, 18):
            scores = {name: mean(v['entity_set']['f1'] for v in record['per_domain'].values())
                      for name, record in dev['candidates'].items()
                      if name.startswith('ta_') and name.endswith(f'_r{rank}')}
            selected = max(scores, key=scores.get)
            if selected != frozen['b1_selection'][str(seed)][f'TA-r{rank}']['selected']:
                raise ValueError('Historical TA winner differs from frozen selection')
            rows.append({'seed': seed, 'rank': rank, 'selected': selected, 'scores': scores})
    hashes.update(sources)
    r200 = {'status': 'complete', 'finished_at_utc': now(), 'verified_input_count': len(hashes),
            'input_sha256': hashes, 'ta_dev_checks': rows, 'new_dare_lambdas': cfg['dare_lambdas'],
            'grid_basis': 'Historical dev evidence only; finite grid around lambda=1; no new test selection'}
    atomic_json(campaign / 'preflight' / 'r200.json', r200)
    atomic_json(campaign / 'input_manifest.json', {'created_at_utc': now(), 'files': hashes})
    decisions = build_analysis_decisions(old)
    coverage = build_cache_coverage(old, decisions)
    expected = {'crossner': (30, 0), 'fewnerd': (84, 7)}
    for dataset, (units, missing) in expected.items():
        row = coverage['datasets'][dataset]
        if (row['delta_joint_unit_count'], row['missing_unit_count']) != (units, missing):
            raise ValueError(f'Unexpected cache coverage: {dataset}')
    atomic_json(campaign / 'preflight' / 'decisions.json', decisions)
    atomic_json(campaign / 'cache_coverage.json', coverage)
    ledger = old_policy_ledger(old)
    atomic_json(campaign / 'preflight' / 'old_policy_ledger.json', ledger)
    atomic_json(campaign / 'preflight' / 'r201.json', {
        'status': 'complete', 'finished_at_utc': now(), 'coverage_sha256': file_hash(campaign / 'cache_coverage.json'),
        'decisions_sha256': file_hash(campaign / 'preflight' / 'decisions.json'),
        'old_policy_ledger_sha256': file_hash(campaign / 'preflight' / 'old_policy_ledger.json')})
    return {'R200': 'complete', 'R201': 'complete', 'missing': len(coverage['missing_units'])}


def export_storage(campaign, cfg, decisions):
    old = Path(cfg['old_campaign'])
    records = {}
    for dataset, block in decisions['datasets'].items():
        records[dataset] = {}
        for seed, detail in block['seeds'].items():
            old_seed = old / dataset / f'seed_{seed}'
            def cost(policy, choices):
                paths = sorted({p for scene, candidate in choices.items()
                                for p in candidate_paths(old_seed, scene, candidate)})
                manifest = {'version': 1, 'choices': choices,
                            'files': [str(p.relative_to(old)) for p in paths]}
                output = campaign / 'counterfactual' / 'deployments' / dataset / f'seed_{seed}' / policy / 'manifest.json'
                write_once(output, manifest)
                receipt = deployment_receipt(paths)
                return {'payload_bytes': receipt['parameter_payload_bytes'],
                        'package_bytes': receipt['file_bytes'] + output.stat().st_size,
                        'manifest_path': str(output), 'routing_manifest_bytes': output.stat().st_size,
                        'manifest_sha256': file_hash(output), 'choices': choices,
                        'files': receipt, 'file_root': str(old),
                        'cost_scope': 'Existing serialized deployment packages once plus actual routing manifest; base and training excluded'}
            reference = cost('I8', dict.fromkeys(block['schema_types'], 'i8'))
            records[dataset][seed] = {}
            for policy, rule in detail['policies'].items():
                value = cost(policy, rule['choices'])
                value.update(reference_payload_bytes=reference['payload_bytes'],
                             reference_package_bytes=reference['package_bytes'],
                             payload_savings=1 - value['payload_bytes'] / reference['payload_bytes'],
                             package_savings=1 - value['package_bytes'] / reference['package_bytes'])
                records[dataset][seed][policy] = value
    write_once(campaign / 'counterfactual' / 'storage_records.json', records)
    return records


def freeze_counterfactual(campaign):
    cfg = configuration(campaign)
    decisions = read(campaign / 'preflight' / 'decisions.json')
    verify_hashes(decisions['input_sha256'])
    old = Path(cfg['old_campaign'])
    coverage = read(campaign / 'cache_coverage.json')
    units = []
    for unit in coverage['missing_units']:
        dataset, seed, scene, candidate = (unit[k] for k in ('dataset', 'seed', 'scene', 'candidate'))
        paths = candidate_paths(old / dataset / f'seed_{seed}', scene, candidate)
        units.append({'dataset': dataset, 'seed': int(seed), 'scene': scene, 'candidate': candidate,
                      'deployment_sha256': {str(p.resolve()): file_hash(p) for p in paths},
                      'example_ids': [e.example_id for e in scene_data(cfg, dataset)[scene]['test']]})
    if len(units) != 7 or sum(len(u['example_ids']) for u in units) != 3500:
        raise ValueError('Unexpected post-review missing union')
    record = {'protocol_sha256': file_hash(campaign / 'protocol.json'),
              'decisions': decisions, 'missing_units': units, 'selection_split': 'val',
              'cache_coverage_sha256': file_hash(campaign / 'cache_coverage.json')}
    export_storage(campaign, cfg, decisions)
    write_once(campaign / 'counterfactual' / 'test_freeze.json', record)
    write_once(campaign / 'decision_freeze.json', record)
    write_once(campaign / 'counterfactual' / 'freeze_complete.json', {
        'status': 'complete', 'test_freeze_sha256': file_hash(campaign / 'counterfactual' / 'test_freeze.json'),
        'storage_records_sha256': file_hash(campaign / 'counterfactual' / 'storage_records.json')})
    return {'status': 'complete', 'units': len(units)}


def select_dare(scores, configs, rank):
    candidates = [spec for spec in configs if spec['rank'] == rank]
    if not candidates:
        raise ValueError('No candidates for rank')
    from .dare import dare_config_id
    best = min(candidates, key=lambda spec: (-scores[dare_config_id(**spec)], spec['drop_rate'], spec['lambda_value']))
    return {'candidate': dare_config_id(**best), 'config': best, 'dev_macro_entity_f1': scores[dare_config_id(**best)]}


def freeze_dare(campaign):
    from .dare import dare_config_id, default_dare_configs
    cfg = configuration(campaign)
    record = {'protocol_sha256': file_hash(campaign / 'protocol.json'), 'seeds': {}, 'deployment_sha256': {},
              'selection_split': 'val', 'tie_rule': 'macro_entity desc, p asc, lambda asc', 'dev_inputs': {}}
    for seed in cfg['crossner_seeds']:
        out = campaign / 'dare' / f'seed_{seed}'
        path = out / 'val_results.json'
        val = read(path)
        if val['identity'] != context(campaign, 'crossner', seed) or not val['complete']:
            raise ValueError('DARE development result incomplete or incompatible')
        specs = default_dare_configs(cfg['b1_mode'])
        expected = [s for s in specs if cfg['b1_mode'] == 'full' or s['rank'] != 8]
        if set(val['candidates']) != {dare_config_id(**s) for s in expected}:
            raise ValueError('DARE development grid incomplete')
        scores = {}
        for name, row in val['candidates'].items():
            if set(row['per_scene']) != set(scene_data(cfg, 'crossner')):
                raise ValueError('DARE dev scenes incomplete')
            score = mean(v['entity_set']['f1'] for v in row['per_scene'].values())
            if score != row['macro_entity_f1']:
                raise ValueError('DARE development aggregate mismatch')
            scores[name] = score
        selected = {str(r): select_dare(scores, specs, r) for r in (16, 18)}
        fixed = {'drop_rate': .5, 'lambda_value': 1., 'rank': 8}
        selected['8'] = (select_dare(scores, specs, 8) if cfg['b1_mode'] == 'full'
                         else {'candidate': dare_config_id(**fixed), 'config': fixed, 'calibrated': False})
        record['seeds'][str(seed)] = selected
        record['dev_inputs'][str(path)] = file_hash(path)
        for row in selected.values():
            package = out / row['candidate'] / 'deploy.pt'
            record['deployment_sha256'][str(package.resolve())] = file_hash(package)
    write_once(campaign / 'dare' / 'test_freeze.json', record)
    return {'status': 'complete', 'seeds': len(record['seeds'])}


def freeze_protocol(campaign):
    cfg = configuration(campaign, preflight=True)
    for name in ('r200.json', 'r201.json', 'gpu_complete.json', 'code_checks.json'):
        if read(campaign / 'preflight' / name)['status'] != 'complete':
            raise ValueError(f'Preflight incomplete: {name}')
    smoke_config = read(campaign / 'preflight' / 'smoke' / 'ai' / 'i2' / 'train_config.json')
    if any(smoke_config.get(k) != v for k, v in cfg.items()):
        raise ValueError('Preflight was run under a different draft configuration')
    if read(campaign / 'environment_doc_validation.json')['status'] != 'passed':
        raise ValueError('Environment doc witness did not pass')
    if not read(campaign / 'preflight' / 'gpu_complete.json')['svd']['passed']:
        raise ValueError('GPU SVD preflight failed')
    verify_hashes(read(campaign / 'input_manifest.json')['files'])
    cfg['status'] = 'm0_frozen'
    cfg['inference_batch_candidates'] = [256]
    cfg['generation_batch_note'] = 'Original formal batch256 retained; new smoke used only to check engineering throughput'
    cfg['stage_peak_mib'] = {'rank-train': 12288, 'rank-test': 15360, 'dare-build': 2048,
                             'dare-dev': 15360, 'dare-test': 15360, 'gap-test': 15360}
    cfg['svd_driver'] = 'gesvd'
    write_once(campaign / 'protocol.json', cfg)
    write_once(campaign / 'protocol_addendum.json', cfg)
    paths = list((ROOT / 'scfc_lora' / 'review_supplement').glob('*.py'))
    paths += list((ROOT / 'tests').glob('test_review_supplement*.py'))
    paths += [ROOT / 'scripts' / 'dispatch_review_supplement.py', ROOT / 'scripts' / 'run_supplement_job.py']
    paths += list((campaign / 'planning').glob('*'))
    paths += [campaign / name for name in ('input_manifest.json', 'cache_coverage.json', 'environment_spec.json',
              'ENVIRONMENT.md', 'environment_doc_validation.json')]
    paths += list((campaign / 'preflight').glob('*.json'))
    hashes = {str(path.resolve()): file_hash(path) for path in paths if path.is_file()}
    hashes.update(read(Path(cfg['old_campaign']) / 'm0_frozen.json')['frozen_files'])
    hashes.update(read(campaign / 'input_manifest.json')['files'])
    hashes.update(read(campaign / 'preflight' / 'decisions.json')['input_sha256'])
    # The legacy runtime validates every listed file before allowing a formal worker.
    record = {'ready_for_formal_runs': True, 'frozen_at_utc': now(), 'plan_version': cfg['plan_version'],
              'protocol_sha256': file_hash(campaign / 'protocol.json'), 'frozen_files': hashes,
              'formal_test_started': False, 'scope': 'Post-review additions; historical test exposure disclosed'}
    write_once(campaign / 'm0_frozen.json', record)
    return {'status': 'complete', 'frozen_files': len(hashes)}


def run_statistics(campaign):
    from .analysis import cluster_bootstrap_test, validation_noise
    cfg = configuration(campaign)
    old = Path(cfg['old_campaign'])
    stats = campaign / 'statistics'
    reps, seed = cfg['bootstrap_reps'], cfg['bootstrap_seed']
    for name, function in [('cluster_bootstrap_test', lambda: cluster_bootstrap_test(old, reps=reps, seed=seed)),
                           ('validation_noise_crossner', lambda: validation_noise(old, 'crossner', reps=reps, seed=seed)),
                           ('validation_noise_fewnerd', lambda: validation_noise(old, 'fewnerd', reps=reps, seed=seed))]:
        path = stats / f'{name}.json'
        if not path.exists():
            atomic_json(path, function())
        print(f'{name}: complete', flush=True)
    atomic_json(stats / 'bootstrap_complete.json', {'status': 'complete', 'reps': reps, 'seed': seed,
                                                    'finished_at_utc': now()})
    return {'status': 'complete'}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--stage', choices=['prepare', 'freeze', 'counterfactual-freeze', 'dare-freeze', 'statistics'], required=True)
    args = parser.parse_args()
    actions = {'prepare': prepare, 'freeze': freeze_protocol, 'counterfactual-freeze': freeze_counterfactual,
               'dare-freeze': freeze_dare, 'statistics': run_statistics}
    print(actions[args.stage](args.campaign.resolve()), flush=True)


if __name__ == '__main__':
    main()
