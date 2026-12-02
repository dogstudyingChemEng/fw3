"""Read-only resource-lineage bridge to the unchanged original scientific audit.

Adds D2/G/witness bindings, actual allocator declarations, and final G/D2/F
controller gates. Engineering rows are never added to formal generation counts.
Corrects only v1's historical merged-prediction directory lookup; packages
remain under merges/, while all old evaluations live under scene/candidate/.
Only an explicit --output writes a new receipt; no models or CUDA are executed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ORIGINAL = ROOT / 'scripts/audit_review_outputs.py'
ORIGINAL_SHA256 = 'a117e0cda98e30835f214943a7279ef06d94187241ee5089008eaed360ec7226'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if digest(ORIGINAL) != ORIGINAL_SHA256:
    raise ValueError('Original scientific audit changed; v2 requires its reviewed hash')
SPEC = importlib.util.spec_from_file_location('review_original_output_audit', ORIGINAL)
base = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base)
require = base.require
SCRIPT_SHA256 = digest(__file__)
ALLOCATOR = 'expandable_segments:True'
CAP_BYTES = 12032 * 2**20


def argument(argv, name):
    require(argv.count(name) == 1, f'Missing or repeated argument: {name}')
    return argv[argv.index(name) + 1]


def compare_witness(new_rows, old_rows):
    require(len(new_rows) == len(old_rows) == 500, 'Expandable witness must contain exactly 500 old val rows')
    require(new_rows == old_rows, 'Expandable raw/token/parsed/gold witness differs from old validation')


def validate_run(record, receipt, *, expandable, hashes):
    launcher = 'run_review_expandable_worker.py' if expandable else 'run_review_capped_worker.py'
    argv = receipt['argv']
    indices = [i for i, item in enumerate(argv) if Path(item).name == launcher]
    require(len(indices) == 1 and argv[indices[0]:] == record['argv'], 'Resource argv/receipt mismatch')
    require(record['pid'] == receipt['child_pid'] and record['cuda_visible_devices'] == str(receipt['gpu'])
            and record['allocator_cap_bytes'] == CAP_BYTES
            and record['stage'] == argument(argv, '--stage'), 'Resource PID/GPU/cap/stage mismatch')
    require(record['amendment_sha256'] == hashes['amendment'], 'Resource amendment mismatch')
    if expandable:
        require(record['allocator_environment'] == ALLOCATOR and record['dataset'] == 'fewnerd'
                and argument(argv, '--dataset') == 'fewnerd' and record['stage'] in {'rank-test', 'gap-test'}
                and receipt['peak_mib'] == 12032 and receipt['margin_mib'] == 1024,
                'Expandable allocator/dataset/resource declaration mismatch')
        for field in ('witness', 'protocol', 'm0', 'launcher'):
            key = 'm0_sha256' if field == 'm0' else field + '_sha256'
            require(record[key] == hashes[field], f'Expandable resource {field} binding mismatch')


class AuditV2(base.Audit):
    def historical(self):
        """Use the frozen old evaluator's actual scene/candidate/split layout."""
        for dataset, frozen in self.old_freeze.items():
            for seed in self.cfg[f'{dataset}_seeds']:
                directory = self.old / dataset / f'seed_{seed}'
                for scene, candidates in frozen['test_union'][str(seed)].items():
                    for candidate in candidates:
                        path = directory / scene / candidate / 'test'
                        self.check(path, self.unit, path, dataset, seed, scene, candidate, 'test',
                                   self.old_paths(dataset, seed, scene, candidate))
                    for candidate in (('i8', 'r0') if scene == frozen['source'] else ('i8', 'r2', 'r4')):
                        path = directory / scene / candidate / 'val'
                        self.check(path, self.unit, path, dataset, seed, scene, candidate, 'val',
                                   self.old_paths(dataset, seed, scene, candidate))

    def registration(self):
        self.resource = {'scope': 'resource declarations and finite witness; not universal GPU equivalence'}
        amendments = {}
        for name in ('R203C', 'R203D', 'R203D2', 'R203E', 'R203F', 'R203G'):
            value = self.read(self.root / f'execution_amendments/{name}.json')
            require(value['id'] == name and value['original_protocol_sha256'] == self.protocol_hash
                    and value['original_m0_sha256'] == self.hash(self.root / 'm0_frozen.json'),
                    f'Resource amendment identity differs: {name}')
            self.bound_hashes(value['new_file_sha256'])
            amendments[name] = value
        d2, parent = amendments['R203D2'], amendments['R203D']
        require(d2['parent_amendment_sha256'] == self.hash(self.root / 'execution_amendments/R203D.json')
                and d2['approved_jobs'] == parent['approved_jobs']
                and d2['resource_override'] == parent['resource_override']
                and d2['scientific_configuration_changes'] == [], 'D2 changes original authorization')
        # This frozen helper only reads JSON/hashes; its CUDA entry point is not called.
        from scripts.run_review_expandable_worker import verify_registration, EXTERNAL_JOBS
        verify_registration(self.root)
        self.amendments, self.external_jobs = amendments, EXTERNAL_JOBS
        self.hash(self.root / 'execution_amendments/R203G_preflight.json')
        self.hash(self.root / 'engineering_expandable/summary.json')
        self.counts['resource_lineage_amendments'] = len(amendments)

    def witness(self):
        summary = self.read(self.root / 'engineering_expandable/summary.json')
        preflight = self.read(self.root / 'execution_amendments/R203G_preflight.json')
        review = self.read(self.root / 'audit/RESOURCE_G_REVIEW.json')
        self.bound_hashes(summary['input_sha256'])
        require(self.hash(preflight['script']) == preflight['script_sha256'] == summary['script_sha256'],
                'Engineering script hash differs')
        new = self.root / 'engineering_expandable/fewnerd_H1_r4_val'
        old = self.old / 'fewnerd/seed_13/H1/r4/val'
        expected = {str(new / name) for name in ('eval_config.json', 'metrics.json', 'predictions.jsonl')}
        require(set(review['engineering_output_sha256']) == expected, 'Resource review witness file set differs')
        self.bound_hashes(review['engineering_output_sha256'])
        require(review['verdict'] == 'no_blocking_resource_issue', 'Resource review does not clear this resource change')
        new_rows = [json.loads(line) for line in (new / 'predictions.jsonl').read_text().splitlines()]
        old_rows = [json.loads(line) for line in (old / 'predictions.jsonl').read_text().splitlines()]
        compare_witness(new_rows, old_rows)
        files = self.old_paths('fewnerd', 13, 'H1', 'r4')
        metrics = self.unit(old, 'fewnerd', 13, 'H1', 'r4', 'val', files)
        require(metrics is not None, 'Old witness metrics missing')
        evaluation, original = self.read(new / 'eval_config.json'), self.read(old / 'eval_config.json')
        for field in ('example_ids', 'schema_types', 'examples_sha256', 'prompt_parser_sha256', 'metric_sha256',
                      'batch_size', 'max_length', 'max_new_tokens'):
            require(evaluation[field] == original[field], f'Engineering eval identity differs: {field}')
        require(evaluation['identity']['files'] == original['identity']['files']
                and evaluation['identity']['scope'] == 'engineering_allocator_old_val_only'
                and evaluation['identity']['allocator'] == ALLOCATOR
                and evaluation['identity']['cap_bytes'] == CAP_BYTES, 'Engineering deployment/allocator identity differs')
        precision = evaluation['precision']
        require(precision['matmul_precision'] == 'highest' and all(precision[k] is False for k in
                ('matmul_allow_tf32', 'cudnn_allow_tf32', 'autocast_enabled')), 'Engineering precision differs')
        stored = self.read(new / 'metrics.json')
        for metric in ('entity_set', 'span_multiset'):
            require(stored[metric] == metrics[metric] == summary['metrics'][metric], 'Engineering dual metrics differ')
        groups = {}
        for name, pattern, expected_count in (
            ('m0_smoke', 'preflight/smoke/**/predictions.jsonl', 350),
            ('allocator_cap', 'preflight_memory_cap/**/predictions.jsonl', 850),
            ('expandable', 'engineering_expandable/**/predictions.jsonl', 500),
        ):
            paths = sorted(self.root.glob(pattern))
            count = 0
            for path in paths:
                self.hash(path)
                with path.open() as handle:
                    count += sum(1 for _ in handle)
            require(count == expected_count, f'Engineering inventory differs: {name}')
            groups[name] = {'rows': count, 'files': list(map(str, paths))}
        require(self.amendments['R203C']['engineering_witness_sha256'] ==
                self.hash(self.root / 'preflight_memory_cap/summary.json'), 'Original cap witness binding differs')
        self.counts['engineering_rows_separate_from_formal'] = sum(v['rows'] for v in groups.values())
        self.resource.update(engineering=groups, engineering_total_rows=1700,
                             formal_expected_rows=self.cfg['expected_new_dev_rows'] + self.cfg['expected_new_test_rows'],
                             witness_comparison_rows=500, resource_review_assurance=review['semantic_assurance'],
                             resource_reviewer_observed_model=review.get('observed_model'))

    def allocator_runs(self):
        receipts = [(path, self.read(path)) for path in sorted((self.root / 'jobs').glob('*/receipt.json'))]
        records, missing_failed = [], []
        for path in sorted((self.root / 'resource_runs').glob('pid_*.json')):
            record = self.read(path)
            expandable = path.name.endswith('_R203G.json')
            matches = [(p, r) for p, r in receipts if r.get('child_pid') == record['pid']]
            require(len(matches) == 1, f'Resource run has no unique job receipt: {path}')
            receipt_path, receipt = matches[0]
            owner = 'R203G' if expandable else 'R203C'
            hashes = {'amendment': self.hash(self.root / f'execution_amendments/{owner}.json')}
            if expandable:
                hashes.update(witness=self.hash(self.root / 'engineering_expandable/summary.json'),
                              protocol=self.protocol_hash, m0=self.hash(self.root / 'm0_frozen.json'),
                              launcher=self.hash(ROOT / 'scripts/run_review_expandable_worker.py'))
            validate_run(record, receipt, expandable=expandable, hashes=hashes)
            require(Path(argument(record['argv'], '--campaign')).resolve() == self.root,
                    'Resource run points to another campaign')
            records.append({'path': str(path), 'receipt': str(receipt_path), 'pid': record['pid'],
                            'allocator': ALLOCATOR if expandable else 'not_recorded_by_R203C',
                            'cap_bytes': CAP_BYTES, 'receipt_status': receipt['status'], 'resource_owner': owner})
        for path, receipt in receipts:
            names = {Path(arg).name for arg in receipt.get('argv', [])}
            expandable = 'run_review_expandable_worker.py' in names
            capped = 'run_review_capped_worker.py' in names
            if not (expandable or capped) or not receipt.get('child_pid'):
                continue
            suffix = '_R203G' if expandable else ''
            record_path = self.root / f'resource_runs/pid_{receipt["child_pid"]}{suffix}.json'
            if not record_path.is_file():
                if receipt['status'] == 'failed':
                    missing_failed.append(str(path))  # Do not invent a pre-initialization allocator observation.
                else:
                    self.pending.add(str(record_path))
        self.resource.update(resource_runs=records, failed_attempts_without_allocator_record=missing_failed)
        self.counts['allocator_run_records'] = len(records)
        self.counts['expandable_run_records'] = sum(r['resource_owner'] == 'R203G' for r in records)

    def terminal_jobs(self, record, names, label):
        require(set(record['jobs']) == set(names), f'{label} controller job inventory differs')
        counts = Counter(row['status'] for row in record['jobs'].values())
        for name, row in record['jobs'].items():
            if row['status'] != 'completed':
                self.pending.add(f'{label}/{name}: {row["status"]}')
                continue
            if 'receipt' in row:
                receipt = self.read(row['receipt'])
                require(receipt['status'] == 'completed' and receipt.get('exit_code') == 0,
                        f'{label} completed job lacks successful receipt: {name}')
                if 'receipt_sha256' in row:
                    require(row['receipt_sha256'] == self.hash(row['receipt']), 'Controller receipt hash differs')
        return dict(counts)

    def controllers(self):
        from scripts.dispatch_review_supplement import build_jobs
        jobs = build_jobs(self.root, self.cfg)
        require(len(jobs) == 55, 'Registered execution matrix no longer contains 55 jobs')
        owners = {job: owner for owner, names in self.external_jobs.items() for job in names}
        result = {}
        state = self.maybe(self.root / 'dispatch/expandable/state.json')
        complete = self.maybe(self.root / 'dispatch/expandable/completion.json')
        if state is not None:
            require(state['external_owners'] == owners, 'G external owners differ')
            result['G'] = self.terminal_jobs(state, [j['name'] for j in jobs], 'G')
        if complete is not None:
            require(complete['external_owners'] == owners, 'G completion owners differ')
            if complete['status'] != 'complete':
                self.pending.add(f'G completion: {complete["status"]}')
            else:
                require(complete['failed_jobs'] == [] and state is not None and
                        all(row['status'] == 'completed' for row in state['jobs'].values()), 'G completion/state mismatch')
        for owner, directory in (('R203D2', 'oom_retry'), ('R203F', 'remaining_retry')):
            state = self.maybe(self.root / f'dispatch/{directory}/state.json')
            complete = self.maybe(self.root / f'dispatch/{directory}/completion.json')
            amendment_hash = self.hash(self.root / f'execution_amendments/{owner}.json')
            if state is not None:
                result[owner] = self.terminal_jobs(state, self.external_jobs[owner], owner)
                if owner == 'R203D2':
                    correction = state['validation_correction']
                    require(correction['id'] == owner and correction['amendment_sha256'] == amendment_hash
                            and correction['script_sha256'] == self.hash(ROOT / 'scripts/retry_review_oom_v2.py')
                            and correction['parent_amendment_sha256'] == self.hash(self.root / 'execution_amendments/R203D.json')
                            and correction['original_recovery_script_sha256'] == self.hash(ROOT / 'scripts/retry_review_oom.py'),
                            'D2 controller validation correction differs')
                else:
                    require(state['amendment_sha256'] == amendment_hash, 'F controller amendment differs')
            if complete is None:
                continue
            if complete['status'] != 'complete':
                self.pending.add(f'{owner} completion: {complete["status"]}')
                continue
            require(complete['attempt3_allowed'] is False, 'Recovery permits unregistered attempt3')
            result[owner + '_completion'] = self.terminal_jobs(complete, self.external_jobs[owner], owner + ' completion')
            require(all(row['status'] == 'completed' for row in complete['jobs'].values()), 'Recovery completion is partial')
            if owner == 'R203D2':
                require(complete['evidence']['validation_correction'] == state['validation_correction']
                        and complete['evidence']['amendment_sha256'] == self.hash(self.root / 'execution_amendments/R203D.json'),
                        'D2 completion lineage differs')
            else:
                require(complete['amendment_sha256'] == amendment_hash
                        and len(complete['queues']) == 2 and all(q['status'] == 'complete' for q in complete['queues']),
                        'F completion lineage/queues differ')
        self.resource['controllers'] = result

    def resource_lineage(self):
        self.check('resource_registration', self.registration)
        if not hasattr(self, 'amendments'):
            return
        for label in ('witness', 'allocator_runs', 'controllers'):
            self.check('resource_' + label, getattr(self, label))

    def run(self):
        self.resource_lineage()
        result = super().run()
        if digest(__file__) != SCRIPT_SHA256:
            self.errors.append({'check': 'v2_script', 'type': 'ValueError', 'message': 'v2 script changed during audit'})
            result.update(status='fail', integrity_status='FAIL')
        result.update(script_path=str(Path(__file__).resolve()), script_sha256=SCRIPT_SHA256,
                      original_scientific_audit={'path': str(ORIGINAL), 'sha256': ORIGINAL_SHA256},
                      scientific_path_correction='Old merge evaluations use seed/scene/candidate/test; only package files use seed/merges/candidate/deploy.pt. v1 remains unchanged.',
                      resource_lineage=getattr(self, 'resource', {}),
                      scope='Original scientific artifact audit plus resource lineage/controller terminal gates; no semantic independence claim')
        return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--output', type=Path, help='Optional new audit JSON receipt; never overwrite')
    args = parser.parse_args()
    result = AuditV2(args.campaign).run()
    if args.output is not None:
        with args.output.open('x') as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'input_sha256'}, ensure_ascii=False, indent=2))
    return int(result['status'] == 'fail' or args.require_complete and result['status'] != 'complete')


if __name__ == '__main__':
    raise SystemExit(main())
