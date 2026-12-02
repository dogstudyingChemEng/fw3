"""Summarize the frozen review campaign without training or changing its protocol.

--dry-run reads protocol, inventories and completion markers only; it does not
read new metric values, create route manifests, or write scientific summaries.
Incomplete formal runs retain pending/None. Use --require-complete for final
paper tables. This post-freeze reporting script records its own SHA separately.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scfc_lora.review_supplement.analysis import (  # noqa: E402
    METRICS, build_cache_coverage, evaluate_counterfactuals, sha256,
)
from scfc_lora.review_supplement.common import configuration, now, read, write_once  # noqa: E402
from scfc_lora.review_supplement.reporting import summarize_dare, summarize_rank_sweep  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def absent(paths):
    return [str(path) for path in paths if not path.is_file()]


def prediction_paths(directory):
    return [directory / name for name in ('eval_config.json', 'predictions.jsonl', 'metrics.json')]


def marker(path, protocol_sha256, *, dataset=None, seed=None, rank=None):
    """A missing marker is pending; a contradictory marker is invalid evidence."""
    if not path.is_file():
        return [str(path)]
    value = read(path)
    require(value.get('status') == 'complete', f'Completion marker is not complete: {path}')
    identity = value['identity']
    expected = {'protocol_sha256': protocol_sha256}
    if dataset is not None:
        expected['dataset'] = dataset
    if seed is not None:
        expected['seed'] = seed
    if rank is not None:
        expected['rank'] = rank
    require(all(identity.get(key) == val for key, val in expected.items()),
            f'Completion identity differs: {path}')
    return []


def inventory(campaign, cfg):
    """Check readiness without reading held-out scores or candidate predictions."""
    old = Path(cfg['old_campaign']).resolve()
    protocol_sha256 = sha256(campaign / 'protocol.json')
    frozen = {dataset: read(old / dataset / 'test_freeze.json') for dataset in ('crossner', 'fewnerd')}
    output = {'counterfactuals': {}, 'rank_sweep': [], 'dare': []}
    cf_freeze = campaign / 'counterfactual/test_freeze.json'
    storage = campaign / 'counterfactual/storage_records.json'
    missing = absent([cf_freeze, storage])
    if cf_freeze.is_file():
        cf = read(cf_freeze)
        require(cf['protocol_sha256'] == protocol_sha256, 'Counterfactual protocol differs')
        coverage = build_cache_coverage(old, cf['decisions'], campaign)
        for dataset in coverage['datasets'].values():
            for unit in dataset['required_units']:
                path = Path(unit['old_path']) if unit['old_usable'] else Path(unit['new_path'])
                missing.extend(absent(prediction_paths(path)))
        for dataset, seed in sorted({(row['dataset'], row['seed']) for row in cf['missing_units']}):
            missing.extend(marker(campaign / 'postreview_predictions' / dataset / f'seed_{seed}' / 'test_complete.json',
                                  protocol_sha256, dataset=dataset, seed=seed))
        output['counterfactuals']['missing_prediction_units'] = coverage['missing_units']
    output['counterfactuals'].update(status='pending' if missing else 'complete',
                                     missing_evidence=sorted(set(missing)))
    for dataset, ranks in cfg['rank_sweep'].items():
        scenes = sorted(frozen[dataset]['schema_types'])
        for seed in cfg[f'{dataset}_seeds']:
            for rank in ranks:
                base = campaign / 'rank_sweep' / dataset / f'seed_{seed}'
                missing = absent([base / f'i{rank}_test_freeze.json'])
                missing += marker(base / f'i{rank}_test_complete.json', protocol_sha256,
                                  dataset=dataset, seed=seed, rank=rank)
                for scene in scenes:
                    missing += absent([base / scene / f'i{rank}' / 'deploy.pt'])
                    missing += absent(prediction_paths(base / scene / f'i{rank}' / 'test'))
                output['rank_sweep'].append(dict(dataset=dataset, seed=seed, rank=rank,
                    status='pending' if missing else 'complete', missing_evidence=sorted(set(missing))))
    dare_freeze_path = campaign / 'dare/test_freeze.json'
    dare_freeze = read(dare_freeze_path) if dare_freeze_path.is_file() else None
    if dare_freeze is not None:
        require(dare_freeze['protocol_sha256'] == protocol_sha256, 'DARE protocol differs')
    for seed in cfg['crossner_seeds']:
        for rank in cfg['dare_output_ranks']:
            missing = absent([dare_freeze_path])
            missing += marker(campaign / 'dare' / f'seed_{seed}' / 'test_complete.json',
                              protocol_sha256, dataset='crossner', seed=seed)
            candidate = None
            if dare_freeze is not None:
                candidate = dare_freeze['seeds'][str(seed)][str(rank)]['candidate']
                base = campaign / 'dare' / f'seed_{seed}' / candidate
                missing += absent([base / 'deploy.pt'])
                for scene in sorted(frozen['crossner']['schema_types']):
                    missing += absent(prediction_paths(base / scene / 'test'))
            output['dare'].append(dict(dataset='crossner', seed=seed, rank=rank, candidate=candidate,
                status='pending' if missing else 'complete', missing_evidence=sorted(set(missing))))
    bootstrap_files = [campaign / 'statistics' / filename for filename in (
        'bootstrap_complete.json', 'cluster_bootstrap_test.json',
        'validation_noise_crossner.json', 'validation_noise_fewnerd.json')]
    missing = absent(bootstrap_files)
    if not missing:
        complete = read(bootstrap_files[0])
        require(complete['status'] == 'complete' and complete['reps'] == cfg['bootstrap_reps']
                and complete['seed'] == cfg['bootstrap_seed'], 'Bootstrap completion configuration differs')
    output['bootstrap'] = dict(status='pending' if missing else 'complete', missing_evidence=missing)
    states = [output['counterfactuals']['status'], output['bootstrap']['status']]
    states += [row['status'] for family in ('rank_sweep', 'dare') for row in output[family]]
    output['status'] = 'complete' if all(state == 'complete' for state in states) else 'pending'
    output['protocol_sha256'] = protocol_sha256
    output['counts'] = {family: {'complete': sum(row['status'] == 'complete' for row in output[family]),
                                'expected': len(output[family])} for family in ('rank_sweep', 'dare')}
    return output


def export_routes(campaign, cfg):
    """Construct real serialized deployment manifests using frozen packages only."""
    protocol_sha256 = sha256(campaign / 'protocol.json')
    old = Path(cfg['old_campaign']).resolve()
    records = []
    for dataset, ranks in cfg['rank_sweep'].items():
        scenes = sorted(read(old / dataset / 'test_freeze.json')['schema_types'])
        for seed in cfg[f'{dataset}_seeds']:
            for rank in ranks:
                base = campaign / 'rank_sweep' / dataset / f'seed_{seed}'
                freeze_path = base / f'i{rank}_test_freeze.json'
                if not freeze_path.is_file():
                    records.append(dict(family='rank_sweep', dataset=dataset, seed=seed, rank=rank,
                                        status='pending', reason=str(freeze_path)))
                    continue
                frozen = read(freeze_path)
                require(frozen['identity']['protocol_sha256'] == protocol_sha256
                        and frozen['identity']['dataset'] == dataset and frozen['identity']['seed'] == seed
                        and frozen['identity']['rank'] == rank, f'Rank freeze identity differs: {freeze_path}')
                require(frozen['selection'] == 'fixed_rank_final_checkpoint_no_dev_selection'
                        and set(frozen['files']) == set(scenes), f'Rank freeze selection/inventory differs: {freeze_path}')
                paths = [base / scene / f'i{rank}' / 'deploy.pt' for scene in scenes]
                missing = absent(paths)
                if missing:
                    records.append(dict(family='rank_sweep', dataset=dataset, seed=seed, rank=rank,
                                        status='pending', missing_evidence=missing))
                    continue
                for scene, path in zip(scenes, paths):
                    item = frozen['files'][scene]
                    require(Path(item['path']).resolve() == path.resolve() and item['sha256'] == sha256(path),
                            f'Rank package differs from freeze: {path}')
                destination = campaign / 'rank_sweep' / dataset / 'deployments' / f'seed_{seed}' / f'I{rank}' / 'manifest.json'
                choices = dict.fromkeys(scenes, f'i{rank}')
                records.append(_route(campaign, destination, choices, paths, 'rank_sweep', dataset, seed, rank))
    frozen_path = campaign / 'dare/test_freeze.json'
    if not frozen_path.is_file():
        records.append(dict(family='dare', status='pending', reason=str(frozen_path)))
        return records
    frozen = read(frozen_path)
    require(frozen['protocol_sha256'] == protocol_sha256, 'DARE frozen protocol differs')
    scenes = sorted(read(old / 'crossner/test_freeze.json')['schema_types'])
    for seed in cfg['crossner_seeds']:
        for rank in cfg['dare_output_ranks']:
            candidate = frozen['seeds'][str(seed)][str(rank)]['candidate']
            require(candidate.endswith(f'_r{rank}'), 'DARE selection rank differs')
            path = campaign / 'dare' / f'seed_{seed}' / candidate / 'deploy.pt'
            if not path.is_file():
                records.append(dict(family='dare', dataset='crossner', seed=seed, rank=rank,
                                    status='pending', reason=str(path)))
                continue
            require(frozen['deployment_sha256'][str(path.resolve())] == sha256(path),
                    f'DARE package differs from freeze: {path}')
            destination = campaign / 'dare/deployments' / f'seed_{seed}' / f'DARE-r{rank}' / 'manifest.json'
            records.append(_route(campaign, destination, dict.fromkeys(scenes, candidate), [path],
                                  'dare', 'crossner', seed, rank))
    return records


def _route(campaign, destination, choices, paths, family, dataset, seed, rank):
    # Keep the old route schema: timestamps/source hashes must not inflate its cost.
    relative = sorted({str(path.resolve().relative_to(campaign)) for path in paths})
    write_once(destination, {'version': 1, 'choices': choices, 'files': relative})
    return dict(family=family, dataset=dataset, seed=seed, rank=rank, status='complete',
                path=str(destination), sha256=sha256(destination), routing_manifest_bytes=destination.stat().st_size)


def pending_counterfactuals(campaign, cfg, readiness):
    decisions = read(campaign / 'preflight/decisions.json')
    result = {'kind': 'postreview_counterfactual_results', 'status': 'pending', 'datasets': {},
              'missing_evidence': readiness['missing_evidence'],
              'scope': 'No incomplete strategy or seed average is evaluated or imputed'}
    for dataset, block in decisions['datasets'].items():
        result['datasets'][dataset] = {'source': block['source'], 'expected_seeds': block['expected_seeds'],
                                      'per_seed': {}, 'aggregate': None, 'status': 'pending'}
        for seed in block['expected_seeds']:
            policies = {}
            for policy, decision in block['seeds'][seed]['policies'].items():
                metrics = {}
                for metric in METRICS:
                    metrics[metric] = {'per_scene': {scene: {'status': 'pending', 'candidate': candidate,
                        'counts': None, 'reference_counts': None, 'recovery': None, 'violation': None}
                        for scene, candidate in decision['choices'].items()}}
                    for population, denominator in (('all_services', len(block['schema_types'])),
                                                     ('targets', len(block['schema_types']) - 1)):
                        metrics[metric][population] = dict(status='pending', denominator=denominator,
                            macro_f1=None, reference_macro_f1=None, violation_count=None,
                            undefined_count=None, all_feasible=None, minimum_recovery=None)
                policies[policy] = dict(status='pending', choices=decision['choices'], decision=decision,
                    metrics=metrics, storage={field: None for field in (
                        'payload_bytes', 'package_bytes', 'reference_payload_bytes', 'reference_package_bytes',
                        'payload_savings', 'package_savings')})
            result['datasets'][dataset]['per_seed'][seed] = policies
    return result


def _report_blocks(family, report):
    if family == 'dare':
        yield 'crossner', report
    else:
        yield from report['datasets'].items()


def csv_rows(family, report):
    """Seed rows preserve pending cells; no pooled partial mean is substituted."""
    population_rows, scene_rows = [], []
    for dataset, block in _report_blocks(family, report):
        for seed, methods in block['per_seed'].items():
            for method, record in methods.items():
                cost = record.get('storage', record.get('cost', {}))
                decision = record.get('decision', {})
                rank_protocol = record.get('rank_protocol', {})
                common = dict(family=family, dataset=dataset, seed=seed, method=method,
                              status=record.get('status', 'complete'),
                              origin=record.get('origin', 'postreview_counterfactual'),
                              rank=rank_protocol.get('rank'), alpha_over_rank=rank_protocol.get('alpha_over_rank'),
                              tau=decision.get('tau'), delta=decision.get('delta'), joint=decision.get('joint'),
                              source_gate_passed=decision.get('source_gate_passed'),
                              deployment_reason=decision.get('deployment_reason'),
                              shared_target_count=len(decision['shared_targets']) if 'shared_targets' in decision else None,
                              changed_scene_count_vs_P=decision.get('changed_scene_count_vs_P'),
                              same_decision_as=decision.get('same_decision_as'))
                common.update({field: cost.get(field) for field in (
                    'payload_bytes', 'package_bytes', 'reference_payload_bytes', 'reference_package_bytes',
                    'payload_savings', 'package_savings')})
                for metric in METRICS:
                    metric_row = record['metrics'][metric]
                    for population in ('all_services', 'targets'):
                        row = metric_row[population]
                        population_rows.append(dict(common, metric=metric, population=population,
                            metric_status=row.get('status', common['status']),
                            **{field: row.get(field) for field in ('macro_f1', 'reference_macro_f1', 'denominator',
                                'violation_count', 'undefined_count', 'all_feasible', 'minimum_recovery')}))
                    for scene, row in metric_row['per_scene'].items():
                        counts, reference = row.get('counts') or {}, row.get('reference_counts') or {}
                        scene_rows.append(dict(common, metric=metric, scene=scene, candidate=row['candidate'],
                            metric_status=row.get('status', common['status']), f1=counts.get('f1'),
                            reference_f1=reference.get('f1'), recovery=row.get('recovery'),
                            violation=row.get('violation'), tp=counts.get('tp'), fp=counts.get('fp'), fn=counts.get('fn')))
    return population_rows, scene_rows


def atomic_csv(path, rows):
    require(bool(rows), f'Cannot write empty CSV: {path}')
    fields = list(rows[0])
    require(all(set(row) == set(fields) for row in rows), 'CSV row schemas differ')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)  # None becomes an empty field, never a zero.
    temporary.replace(path)


def run(campaign, *, dry_run=False, require_complete=False):
    campaign = campaign.resolve()
    cfg = configuration(campaign)
    provenance = {'script_path': str(Path(__file__).resolve()), 'script_sha256': sha256(__file__),
                  'protocol_sha256': sha256(campaign / 'protocol.json'),
                  'm0_frozen_sha256': sha256(campaign / 'm0_frozen.json'),
                  'started_at_utc': now(),
                  'scope': 'Post-freeze reporting-only wrapper; frozen analysis/reporting algorithms unchanged'}
    readiness = inventory(campaign, cfg)
    if dry_run:
        return {'dry_run': True, 'status': readiness['status'], 'readiness': readiness, 'provenance': provenance}
    if require_complete and readiness['status'] != 'complete':
        raise RuntimeError('Campaign has pending evidence; use --dry-run to list it. No reports or routes written.')
    routes = export_routes(campaign, cfg)
    old = Path(cfg['old_campaign']).resolve()
    if readiness['counterfactuals']['status'] == 'complete':
        frozen = read(campaign / 'counterfactual/test_freeze.json')
        counterfactual = evaluate_counterfactuals(old, campaign, frozen['decisions'],
                                                  read(campaign / 'counterfactual/storage_records.json'))
        counterfactual['status'] = 'complete'
    else:
        counterfactual = pending_counterfactuals(campaign, cfg, readiness['counterfactuals'])
    reports = {'counterfactuals': counterfactual, 'rank_sweep': summarize_rank_sweep(old, campaign, cfg),
               'dare': summarize_dare(old, campaign, cfg)}
    status = 'complete' if readiness['status'] == 'complete' and all(
        report['status'] == 'complete' for report in reports.values()) else 'pending'
    if require_complete and status != 'complete':
        raise RuntimeError('Evidence became incomplete during summarization; final reports not written')
    destinations = {'counterfactuals': campaign / 'statistics/counterfactuals.json',
                    'rank_sweep': campaign / 'tables/rank_sweep.json',
                    'dare': campaign / 'tables/dare.json'}
    outputs = {}
    for family, report in reports.items():
        report['reporting_provenance'] = provenance
        atomic_json(destinations[family], report)
        outputs[str(destinations[family])] = sha256(destinations[family])
        populations, scenes = csv_rows(family, report)
        for label, rows in (('populations', populations), ('scenes', scenes)):
            path = campaign / 'tables' / f'{family}_{label}.csv'
            atomic_csv(path, rows)
            outputs[str(path)] = sha256(path)
    manifest = dict(provenance, finished_at_utc=now(), status=status, readiness=readiness,
                    deployment_manifests=routes, outputs_sha256=outputs,
                    csv_missing_value='empty field = pending/undefined, not zero')
    atomic_json(campaign / 'tables/reporting_manifest.json', manifest)
    return {'status': status, 'outputs': list(outputs), 'manifest': str(campaign / 'tables/reporting_manifest.json')}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true', help='Check readiness only, without scores or writes')
    parser.add_argument('--require-complete', action='store_true', help='Refuse partial final reports')
    args = parser.parse_args()
    result = run(args.campaign, dry_run=args.dry_run, require_complete=args.require_complete)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
