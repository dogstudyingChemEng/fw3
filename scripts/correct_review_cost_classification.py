"""Correct one engineering receipt's label without changing the bound ledger."""
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / 'artifacts/review_supplement_20261202_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = CAMPAIGN / 'cost_ledger.json'
    target = CAMPAIGN / 'cost_ledger_corrected.json'
    old = json.loads(source.read_text())
    assert old['status'] == 'counts_complete'
    out = deepcopy(old)
    matched = [row for row in out['worker_receipts']
               if Path(row['path']).parent.name == 'r203c_allocator_witness']
    assert len(matched) == 1 and matched[0]['stage'] == 'unknown'
    receipt = Path(matched[0]['path'])
    raw = json.loads(receipt.read_text())
    assert 'scripts/profile_review_eval_memory.py' in raw['argv']
    matched[0]['stage'] = 'engineering-allocator-witness'
    stages = defaultdict(lambda: dict(attempts=0, worker_wall_seconds=0.0,
                                     failed_worker_wall_seconds=0.0))
    purposes = defaultdict(lambda: dict(attempts=0, finished_worker_wall_seconds=0.0))
    for row in out['worker_receipts']:
        stage = row['stage']
        assert stage != 'unknown'
        purpose = ('engineering_preflight' if stage == 'preflight' or
                   stage.startswith('engineering-') else 'formal_campaign_attempts')
        seconds = row['worker_wall_seconds']
        assert row['finished_utc'] is not None and seconds is not None
        stages[stage]['attempts'] += 1
        stages[stage]['worker_wall_seconds'] += seconds
        if row['status'] != 'completed':
            stages[stage]['failed_worker_wall_seconds'] += seconds
        purposes[purpose]['attempts'] += 1
        purposes[purpose]['finished_worker_wall_seconds'] += seconds
    out['worker_costs_by_stage'] = dict(stages)
    out['worker_costs_by_purpose'] = dict(purposes)
    out['limits'] = [line for line in out['limits']
                     if not line.startswith('Allocator witness and standalone')]
    out['limits'].append('Both allocator witnesses have wrapper receipts and are included as engineering. '
                         'Standalone preflight SVD and any work outside recorded wrappers are not covered '
                         'by worker-presence sums; coverage is not an exclusive GPU-time measurement.')
    out['classification_correction'] = {
        'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
        'original_ledger': str(source), 'original_sha256': sha(source),
        'script': str(Path(__file__).resolve()), 'script_sha256': sha(Path(__file__)),
        'receipt': str(receipt), 'receipt_sha256': sha(receipt),
        'reason': 'R203C 850-row allocator witness was labeled unknown/formal; it is engineering.',
        'changed_fields': ['worker_receipts stage for this one receipt', 'worker_costs_by_stage',
                           'worker_costs_by_purpose', 'limits'],
        'scientific_counts_and_predictions_unchanged': True,
    }
    assert abs(sum(x['finished_worker_wall_seconds'] for x in purposes.values()) -
               sum(x['finished_worker_wall_seconds'] for x in old['worker_costs_by_purpose'].values())) < 1e-8
    for key in ('formal_training', 'predictions', 'count_checks', 'input_sha256',
                'any_gpu_worker_presence_seconds', 'per_gpu_worker_presence_seconds'):
        assert out[key] == old[key]
    with target.open('x') as stream:
        json.dump(out, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'path': str(target), 'sha256': sha(target), 'purposes': purposes}))


if __name__ == '__main__':
    main()
