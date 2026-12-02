"""Account for observed post-review work without reading or selecting F1 scores.

Completed output counts are separate from archived partial work and engineering
checks. Worker wall time includes loading, internal resource waits and retries;
it is neither exclusive accelerator time nor a cloud billing estimate.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scfc_lora.review_supplement.common import configuration  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def union_seconds(intervals):
    end = None
    total = 0.0
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError('Negative time interval')
        total += max(0.0, stop - max(start, end if end is not None else start))
        end = max(stop, end if end is not None else stop)
    return total


def prediction_inventory(root, pattern, sources):
    records = []
    for path in sorted(root.glob(pattern)):
        # Count persisted rows, including incomplete units; do not impute scores.
        with path.open() as stream:
            lines = sum(bool(line.strip()) for line in stream)
        metrics_path = path.with_name('metrics.json')
        metrics = read(metrics_path) if metrics_path.exists() else {}
        sources[str(path)] = sha(path)
        if metrics_path.exists():
            sources[str(metrics_path)] = sha(metrics_path)
        completed = bool(metrics) and metrics.get('samples') == lines
        if metrics and not completed:
            raise ValueError(f'Metric/row count mismatch: {path}')
        records.append({
            'path': str(path), 'persisted_rows': lines, 'complete_unit': completed,
            'segment_seconds': metrics.get('last_segment_seconds'),
            'segment_samples': metrics.get('last_segment_samples'),
            'segment_generated_tokens': metrics.get('last_segment_generated_tokens'),
            'peak_allocated_bytes': metrics.get('peak_allocated_bytes'),
            'peak_reserved_bytes': metrics.get('peak_reserved_bytes'),
        })
    return {
        'completed_units': sum(r['complete_unit'] for r in records),
        'completed_rows': sum(r['persisted_rows'] for r in records if r['complete_unit']),
        'partial_rows': sum(r['persisted_rows'] for r in records if not r['complete_unit']),
        'records': records,
    }


def build(campaign, cfg):
    now = datetime.now(timezone.utc)
    cutoff = now.timestamp()
    receipt_rows, gpu_intervals = [], defaultdict(list)
    sources = {str(campaign / 'protocol.json'): sha(campaign / 'protocol.json'),
               str(Path(__file__).resolve()): sha(Path(__file__).resolve())}
    for path in sorted((campaign / 'jobs').glob('*/receipt.json')):
        receipt = read(path)
        argv = receipt.get('argv', [])
        stage = argv[argv.index('--stage') + 1] if '--stage' in argv else 'unknown'
        if any(str(arg).endswith('/profile_review_expandable_eval.py') for arg in argv):
            stage = 'engineering-expandable-eval'
        start = stamp(receipt['started_utc']) if receipt.get('started_utc') else None
        stop = stamp(receipt['finished_utc']) if receipt.get('finished_utc') else None
        created = stamp(receipt['created_utc']) if receipt.get('created_utc') else None
        seconds = stop - start if start is not None and stop is not None else None
        if seconds is not None and seconds < 0:
            raise ValueError(f'Invalid receipt clock: {path}')
        if start is not None and stop is not None:
            gpu_intervals[receipt['gpu']].append((start, stop))
        receipt_rows.append({
            'path': str(path), 'status': receipt['status'], 'stage': stage,
            'gpu': receipt.get('gpu'), 'started_utc': receipt.get('started_utc'),
            'finished_utc': receipt.get('finished_utc'), 'worker_wall_seconds': seconds,
            'wrapper_admission_wait_seconds':
                (start if start is not None else stop) - created
                if created is not None and (start is not None or stop is not None) else None,
            'elapsed_since_start_at_snapshot': cutoff - start if start is not None and stop is None else None,
            'duration_status': 'finished_receipt' if stop is not None else 'unfinished_or_stale; excluded_from_cost_sum',
            'peak_admission_mib': receipt.get('peak_mib'),
        })
        sources[str(path)] = sha(path)
    by_stage = defaultdict(lambda: {'attempts': 0, 'worker_wall_seconds': 0.0,
                                  'failed_worker_wall_seconds': 0.0})
    by_purpose = defaultdict(lambda: {'attempts': 0, 'finished_worker_wall_seconds': 0.0})
    for row in receipt_rows:
        group = by_stage[row['stage']]
        group['attempts'] += 1
        group['worker_wall_seconds'] += row['worker_wall_seconds'] or 0.0
        if row['status'] == 'failed':
            group['failed_worker_wall_seconds'] += row['worker_wall_seconds'] or 0.0
        purpose = ('engineering_preflight' if row['stage'] in ('preflight', 'engineering-expandable-eval')
                   else 'formal_campaign_attempts')
        by_purpose[purpose]['attempts'] += 1
        by_purpose[purpose]['finished_worker_wall_seconds'] += row['worker_wall_seconds'] or 0.0

    patterns = {
        'crossner_rank_test': 'rank_sweep/crossner/seed_*/*/i*/test/predictions.jsonl',
        'fewnerd_rank_test': 'rank_sweep/fewnerd/seed_*/*/i*/test/predictions.jsonl',
        'dare_dev': 'dare/seed_*/dare_*/*/val/predictions.jsonl',
        'dare_test': 'dare/seed_*/dare_*/*/test/predictions.jsonl',
        'counterfactual_gap_test': 'postreview_predictions/*/seed_*/*/*/test/predictions.jsonl',
        'engineering_m0': 'preflight/smoke/**/predictions.jsonl',
        'engineering_allocator_witness': 'preflight_memory_cap/**/predictions.jsonl',
        'engineering_expandable_witness': 'engineering_expandable/**/predictions.jsonl',
        'archived_failed_attempts': 'failed_attempts/**/predictions.jsonl',
    }
    predictions = {name: prediction_inventory(campaign, pattern, sources) for name, pattern in patterns.items()}
    models, pending_models = [], []
    for path in sorted(campaign.glob('rank_sweep/*/seed_*/*/i*/train_metrics.json')):
        metrics = read(path)
        sources[str(path)] = sha(path)
        deployment = path.with_name('deploy.pt')
        if not deployment.exists():
            pending_models.append(str(path))
            continue
        sources[str(deployment)] = sha(deployment)
        models.append({
            'path': str(path), 'steps': metrics['steps'],
            'elapsed_seconds': metrics['elapsed_seconds'],
            'peak_allocated_bytes': metrics.get('peak_allocated_bytes'),
            'peak_reserved_bytes': metrics.get('peak_reserved_bytes'),
            'usable_samples': metrics.get('usable_samples'),
            'dropped_samples': metrics.get('dropped_samples'),
        })
    builds = []
    for path in sorted(campaign.glob('dare/seed_*/build_complete.json')):
        value = read(path)
        sources[str(path)] = sha(path)
        diag = value['diagnostics']
        builds.append({'path': str(path), 'svd_calls': diag['svd_calls'],
                       'svd_seconds': diag['svd_seconds'],
                       'build_seconds': value['elapsed_seconds'],
                       'svd_device': diag['svd_device'], 'svd_dtype': diag['svd_dtype'],
                       'svd_driver': diag['svd_driver']})
    archived_training, failed_keys = [], set()
    failure_paths = list(campaign.glob('failed_attempts/**/train_memory.json'))
    failure_paths += [path for path in campaign.glob('rank_sweep/*/seed_*/*/i*/train_memory.json')
                     if read(path).get('status') == 'failed']
    for path in sorted(failure_paths):
        memory = read(path)
        if memory.get('status') != 'failed':
            raise ValueError(f'Unexpected nonfailed memory record in failure inventory: {path}')
        archived_job = next((re.fullmatch(r'(.+_train)_attempt(\d+).*', part) for part in path.parts
                             if re.fullmatch(r'(.+_train)_attempt(\d+).*', part)), None)
        if archived_job:
            job, attempt = archived_job.group(1), int(archived_job.group(2))
        else:
            parts = path.relative_to(campaign / 'rank_sweep').parts
            job = f'{parts[0]}_{parts[3]}_s{parts[1].removeprefix("seed_")}_train'
            receipts = list((campaign / 'jobs').glob(f'{job}_attempt*/receipt.json'))
            if not receipts:
                raise ValueError(f'Failed model without a job receipt: {path}')
            attempt = max(int(p.parent.name.rsplit('_attempt', 1)[1]) for p in receipts)
        key = (job, attempt, path.parent.parent.name)
        if key in failed_keys:
            raise ValueError(f'Duplicate failed attempt/scene across archive and active paths: {key}')
        failed_keys.add(key)
        sources[str(path)] = sha(path)
        log = path.with_name('train.jsonl')
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
        if log.exists():
            sources[str(log)] = sha(log)
        steps = [row['step'] for row in rows]
        if steps != list(range(1, len(steps) + 1)):
            raise ValueError(f'Archived training log is not a contiguous step prefix: {log}')
        reported = memory.get('completed_steps')
        if reported is not None and reported != len(steps):
            raise ValueError(f'Archived training memory/log step count differs: {path}')
        archived_training.append({'path': str(path), 'job': job, 'attempt': attempt,
                                  'scene': path.parent.parent.name, 'error_type': memory.get('error_type'),
                                  'logged_completed_updates': len(steps),
                                  'reported_completed_steps': reported,
                                  'uncompleted_backward_compute': 'unknown; not an optimizer update'})
    engineering_training = []
    for path in sorted(campaign.glob('preflight/smoke/**/train_metrics.json')):
        value = read(path)
        sources[str(path)] = sha(path)
        engineering_training.append({'path': str(path), 'steps': value['steps'],
                                     'train_loop_seconds': value['elapsed_seconds']})
    svd_preflight_path = campaign / 'preflight/svd_gpu.json'
    svd_preflight = read(svd_preflight_path)
    sources[str(svd_preflight_path)] = sha(svd_preflight_path)
    expected = {'crossner_rank_test': 22554, 'fewnerd_rank_test': 55000,
                'dare_dev': 152712, 'dare_test': 22554, 'counterfactual_gap_test': 3500}
    if cfg.get('b1_mode') != 'matched_only':
        raise ValueError('Ledger expectation requires the frozen matched_only protocol')
    count_checks = {
        name: predictions[name]['completed_rows'] == count and predictions[name]['partial_rows'] == 0
        for name, count in expected.items()
    }
    count_checks.update(models=len(models) == 155 and not pending_models,
                        steps=sum(x['steps'] for x in models) == 42000,
                        dense_svd=sum(x['svd_calls'] for x in builds) == 384,
                        all_wrapper_receipts_terminal=all(x['finished_utc'] is not None for x in receipt_rows))
    intervals = [item for values in gpu_intervals.values() for item in values]
    wall_span = max((b for _, b in intervals), default=0) - min((a for a, _ in intervals), default=0)
    return {
        'status': 'counts_complete' if all(count_checks.values()) else 'partial',
        'recorded_at_utc': now.isoformat(), 'protocol_sha256': sha(campaign / 'protocol.json'),
        'expected_formal_rows': expected, 'count_checks': count_checks,
        'formal_training': {'models': len(models), 'steps': sum(x['steps'] for x in models),
                            'train_loop_seconds': sum(x['elapsed_seconds'] for x in models),
                            'records': models, 'pending_deployment_records': pending_models},
        'failed_training': {'known_completed_updates': sum(x['logged_completed_updates'] for x in archived_training),
                            'records': archived_training},
        'engineering_training': engineering_training,
        'engineering_svd': {'calls': len(svd_preflight['shapes']),
                            'svd_seconds': sum(x['svd_seconds'] for x in svd_preflight['shapes'].values()),
                            'source': str(svd_preflight_path)},
        'dare_construction': builds, 'predictions': predictions,
        'worker_costs_by_stage': dict(by_stage),
        'worker_costs_by_purpose': dict(by_purpose),
        'receipt_status_counts': dict(Counter(x['status'] for x in receipt_rows)),
        'worker_receipts': receipt_rows,
        'per_gpu_worker_presence_seconds': {str(k): union_seconds(v) for k, v in gpu_intervals.items()},
        'any_gpu_worker_presence_seconds': union_seconds(intervals),
        'first_to_last_worker_wall_seconds': wall_span,
        'input_sha256': sources,
        'limits': [
            'GPU workers share cards with unrelated processes; no exclusive GPU hours or rental cost is inferred.',
            'Worker time includes model loading, internal waits and failed retries; train/generation/SVD timers overlap it.',
            'Time sums/unions include finished receipts only. Running or stale receipts have unknown actual duration, not a guaranteed lower bound.',
            'Scheduler wait before wrapper creation is not in admission-wait totals; dispatcher state/timestamps retain that history.',
            'Only persisted partial generation is counted for failures; unflushed generation and failed backward work are unknown.',
            'Formal work counts exclude engineering and archived failed attempts; prior campaign cache reuse is not new generation.',
            'Training loop timers do not include all data preparation, serialization or base-model loading costs.',
            'CPU bootstrap/reporting time is not reconstructed from GPU wrapper receipts.',
            'Allocator witness and standalone preflight SVD have no wrapper receipt in jobs/; their full worker presence is not covered by these sums/unions.',
            'Running snapshots are not atomic across files. Only a final snapshot after all writers finish can certify the complete counts.',
            'Count completion alone is not scientific integrity approval; final reporting and independent audit remain required.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    ledger = build(campaign, configuration(campaign))
    if args.require_complete and ledger['status'] != 'counts_complete':
        raise ValueError(f'Campaign counts incomplete: {ledger["count_checks"]}')
    if args.output.exists():
        raise FileExistsError(f'Use a fresh ledger path: {args.output}')
    atomic_json(args.output, ledger)
    print(json.dumps({'output': str(args.output.resolve()), 'status': ledger['status'],
                      'checks': ledger['count_checks']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
