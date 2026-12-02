"""R203F: four explicit recoveries; never edit frozen code or D/E state.

GPU2 has a serial rank-training queue; GPU3 has a serial uncapped inference
queue. Queues may run concurrently. Whole failed scenes/test units are archived,
never resumed at a training step or concatenated with old predictions. Only
attempt2 is permitted, and a new failure stops its corresponding queue.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scfc_lora.review_supplement.common import configuration, now, read  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json, file_hash  # noqa: E402
from scripts.run_supplement_job import available_memory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JOBS = {
    'fewnerd_i4_s13_train': {'queue': 'train', 'seed': 13, 'stage': 'rank-train', 'rank': 4},
    'fewnerd_i4_s123_train': {'queue': 'train', 'seed': 123, 'stage': 'rank-train', 'rank': 4},
    'fewnerd_i4_s3407_test': {'queue': 'test', 'seed': 3407, 'stage': 'rank-test', 'rank': 4},
    'gap_fewnerd_s13': {'queue': 'test', 'seed': 13, 'stage': 'gap-test', 'rank': None},
}
RESOURCE = {'train_gpu': 2, 'train_peak_mib': 12544, 'test_gpu': 3, 'test_peak_mib': 15360,
            'margin_mib': 1024, 'max_attempt': 2, 'serial_per_queue': True, 'uncapped': True}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def live(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].strip().split()[0] != 'Z'
    except FileNotFoundError:
        return False


def tree_hashes(path):
    require(path.is_dir() and not path.is_symlink(), f'Unsafe or missing directory: {path}')
    contents = list(path.rglob('*'))
    require(not any(item.is_symlink() for item in contents), f'Symlink in evidence directory: {path}')
    return {str(item.relative_to(path)): file_hash(item) for item in sorted(contents) if item.is_file()}


def verify_amendment(campaign, cfg):
    path = campaign / 'execution_amendments/R203F.json'
    amendment = read(path)
    require(amendment.get('id') == 'R203F', 'R203F amendment required')
    require(amendment.get('new_file_sha256', {}).get(str(Path(__file__).resolve())) == file_hash(Path(__file__)),
            'R203F must bind this exact script')
    for filename, digest in amendment['new_file_sha256'].items():
        require(file_hash(Path(filename)) == digest, f'R203F code changed: {filename}')
    for key, filename in (('original_protocol_sha256', 'protocol.json'), ('original_m0_sha256', 'm0_frozen.json')):
        require(amendment.get(key) == file_hash(campaign / filename), f'R203F original identity differs: {filename}')
    names = amendment.get('approved_jobs', [])
    require(isinstance(names, list) and len(names) == 4 and set(names) == set(JOBS), 'Unapproved recovery inventory')
    require(amendment.get('resource_override') == RESOURCE, 'Unapproved recovery resources')
    require({2, 3}.issubset(cfg['allowed_gpus']) and cfg['worker_margin_mib'] == 1024
            and cfg['eval_batch'] == 256 and 4 in cfg['rank_sweep']['fewnerd'], 'Frozen configuration differs')
    return amendment, file_hash(path)


def command(campaign, spec, python, capped=False):
    prefix = [python, '-u', str(ROOT / 'scripts/run_review_capped_worker.py')] if capped else [
        python, '-u', '-m', 'scfc_lora.review_supplement.worker']
    argv = prefix + ['--campaign', str(campaign), '--stage', spec['stage'], '--dataset', 'fewnerd',
                     '--seed', str(spec['seed'])]
    return argv + ['--rank', str(spec['rank'])] if spec['rank'] is not None else argv


def completion_path(campaign, spec):
    if spec['stage'] == 'gap-test':
        return campaign / 'postreview_predictions/fewnerd' / f"seed_{spec['seed']}" / 'test_complete.json'
    stage = 'train' if spec['queue'] == 'train' else 'test'
    return campaign / 'rank_sweep/fewnerd' / f"seed_{spec['seed']}" / f"i4_{stage}_complete.json"


def original_evidence(campaign, name):
    spec = JOBS[name]
    root = campaign / 'jobs' / f'{name}_attempt1'
    receipt, text = read(root / 'receipt.json'), (root / 'worker.log').read_text()
    require(receipt.get('status') == 'failed' and receipt.get('exit_code') not in (None, 0)
            and not any(live(receipt.get(k)) for k in ('wrapper_pid', 'child_pid')), 'Original worker is not failed/dead')
    argv = receipt.get('argv', [])
    require(bool(argv) and Path(argv[0]).is_file()
            and argv == command(campaign, spec, argv[0], capped=spec['queue'] == 'test'), 'Original command differs')
    if spec['queue'] == 'train':
        require(receipt.get('peak_mib') == 12288 and 'TimeoutError: CUDA memory admission timed out' in text
                and 'dict(context, step=0)' in text, 'Original failure is not step-zero admission timeout')
    else:
        require(receipt.get('peak_mib') == 12032 and 'OutOfMemoryError' in text
                and 'CUDA OOM after 3 attempts with unchanged batch size 244' in text,
                'Original inference failure is not the registered capped second-batch OOM')
    return receipt, text, {str(path): file_hash(path) for path in (root / 'receipt.json', root / 'worker.log')}


def timeout_scene(directory):
    memory = read(directory / 'train_memory.json')
    require(memory.get('status') == 'failed' and memory.get('completed_steps') == 0
            and memory.get('error_type') == 'TimeoutError'
            and 'CUDA memory admission timed out' in memory.get('error', ''), 'Scene is not a zero-step admission timeout')
    require(not any((directory / filename).exists() for filename in ('deploy.pt', 'train_fp32.pt', 'train_metrics.json')),
            'Failed scene contains saved weights/results')
    log = directory / 'train.jsonl'
    require(not log.exists() or not log.read_text().strip(), 'Step-zero scene contains prior training steps')
    return memory


def train_units(campaign, cfg, name, receipt_sha256):
    spec = JOBS[name]
    seed_root = campaign / 'rank_sweep/fewnerd' / f"seed_{spec['seed']}"
    manifest = read(Path(cfg['old_campaign']) / 'm0_data/fewnerd_manifest.json')
    preserved, moves, adopted, hashes = {}, [], [], {}
    legacy_root = campaign / 'failed_attempts' / f'{name}_attempt1'
    legacy_path = legacy_root / 'archive_receipt.json'
    if legacy_path.exists():
        legacy = read(legacy_path)
        require(legacy.get('status') == 'complete' and legacy.get('identity') == {
            'protocol_sha256': file_hash(campaign / 'protocol.json'), 'failed_receipt_sha256': receipt_sha256,
            'job': name}, 'Legacy archive identity differs')
        hashes[str(legacy_path)] = file_hash(legacy_path)
        for row in legacy['units']:
            source, target = Path(row['source']), Path(row['destination'])
            scene = source.parent.name
            require(scene in manifest['scenes'] and source.resolve() == (seed_root / scene / 'i4').resolve()
                    and target.resolve() == (legacy_root / scene / 'i4').resolve() and not source.exists(),
                    'Legacy archive paths differ or failed scene has reappeared')
            memory = timeout_scene(target)
            require(row['train_memory_sha256'] == file_hash(target / 'train_memory.json'), 'Legacy memory record changed')
            adopted.append({'source': str(source), 'destination': str(target), 'files_sha256': tree_hashes(target),
                            'memory_record': memory, 'status': 'adopted_existing_archive'})
    for scene in sorted(manifest['scenes']):
        path = seed_root / scene / 'i4'
        if not path.exists():
            continue
        deployed = (path / 'deploy.pt').is_file()
        raw = (path / 'train_fp32.pt').exists()
        if deployed or raw:
            memory = read(path / 'train_memory.json')
            require(deployed and memory.get('status') == 'completed'
                    and memory.get('completed_steps') == cfg['fewnerd_steps']
                    and all((path / filename).is_file() for filename in
                            ('train_metrics.json', 'train_config.json', 'deployment.json')),
                    'Partial training weights cannot be archived')
            preserved[str(path)] = tree_hashes(path)
        else:
            memory = timeout_scene(path)
            moves.append({'source': str(path), 'relative_destination': str(Path(scene) / 'i4'),
                          'files_sha256': tree_hashes(path), 'memory_record': memory})
    require(bool(moves or adopted), 'No verified failed training scene or prior archive')
    return moves, adopted, preserved, hashes


def test_units(campaign, cfg, name, log):
    spec = JOBS[name]
    old = Path(cfg['old_campaign'])
    manifest = read(old / 'm0_data/fewnerd_manifest.json')['scenes']
    units, inputs = [], {}
    if spec['stage'] == 'rank-test':
        base = campaign / 'rank_sweep/fewnerd' / f"seed_{spec['seed']}"
        freeze_path = base / 'i4_test_freeze.json'
        frozen = read(freeze_path)
        require(frozen['identity'] == {'protocol_sha256': file_hash(campaign / 'protocol.json'), 'dataset': 'fewnerd',
                'seed': spec['seed'], 'rank': 4, 'plan_version': cfg['plan_version']}
                and frozen['selection'] == 'fixed_rank_final_checkpoint_no_dev_selection'
                and set(frozen['files']) == set(manifest), 'Rank test freeze differs')
        for scene in sorted(manifest):
            package = base / scene / 'i4/deploy.pt'
            row = frozen['files'][scene]
            require(Path(row['path']).resolve() == package.resolve() and file_hash(package) == row['sha256'],
                    'Rank test package changed')
            units.append((scene, 'i4', base / scene / 'i4/test', {str(package.resolve()): row['sha256']}))
    else:
        freeze_path = campaign / 'counterfactual/test_freeze.json'
        frozen = read(freeze_path)
        require(frozen['protocol_sha256'] == file_hash(campaign / 'protocol.json'), 'Gap freeze protocol differs')
        for row in frozen['missing_units']:
            if row['dataset'] == 'fewnerd' and row['seed'] == spec['seed']:
                units.append((row['scene'], row['candidate'], campaign / 'postreview_predictions/fewnerd' /
                    f"seed_{spec['seed']}" / row['scene'] / row['candidate'] / 'test', row['deployment_sha256']))
    inputs[str(freeze_path)] = file_hash(freeze_path)
    events = []
    for line in log.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get('event') == 'cuda_oom_exhausted':
            events.append(value)
    moves, preserved = [], {}
    for scene, candidate, path, packages in units:
        for filename, digest in packages.items():
            require(file_hash(Path(filename)) == digest, 'Inference package differs from frozen bytes')
            inputs[filename] = digest
        if not path.exists():
            continue
        evaluation = read(path / 'eval_config.json')
        identity = evaluation['identity']
        require(identity.get('protocol_sha256') == file_hash(campaign / 'protocol.json')
                and identity.get('dataset') == 'fewnerd' and identity.get('seed') == spec['seed']
                and identity.get('scene') == scene and identity.get('candidate') == candidate
                and identity.get('split') == 'test' and identity.get('files') == packages,
                'Original test-unit identity differs')
        expected_ids = [row['example_id'] for row in manifest[scene]['test']]
        require(evaluation['example_ids'] == expected_ids and evaluation['batch_size'] == 256
                and evaluation['max_length'] == cfg['max_length']
                and evaluation['max_new_tokens'] == cfg['max_new_tokens'], 'Frozen inference batch/examples differ')
        rows = [json.loads(line) for line in (path / 'predictions.jsonl').read_text().splitlines()]
        require([row['example_id'] for row in rows] == expected_ids[:len(rows)]
                and all(row['scene_id'] == scene for row in rows), 'Partial prediction prefix identity differs')
        if (path / 'metrics.json').exists():
            require(len(rows) == len(expected_ids) and read(path / 'metrics.json')['samples'] == len(rows),
                    'Completed test unit has incomplete prediction inventory')
            preserved[str(path)] = tree_hashes(path)
            continue
        require(scene == 'H1' and len(rows) == 256 and len(expected_ids) == 500,
                'Unregistered partial test unit; only H1 first 256/500 rows may be archived')
        require(any(Path(row.get('output', '')).resolve() == path.resolve() and row.get('offset') == 256
                    and row.get('batch_size') == 244 for row in events), 'Worker log does not bind this second-batch OOM')
        moves.append({'source': str(path), 'relative_destination': str(Path(scene) / candidate / 'test'),
                      'files_sha256': tree_hashes(path), 'discarded_partial_rows': len(rows),
                      'registered_examples': len(expected_ids), 'concatenate_predictions': False})
    require(len(moves) == 1, 'Expected exactly one registered incomplete H1 test unit')
    return moves, [], preserved, inputs


def preserve_check(journal):
    for filename, digest in journal['immutable_inputs_sha256'].items():
        require(file_hash(Path(filename)) == digest, f'Original input changed: {filename}')
    for directory, contents in journal['preserved_completed_units'].items():
        # Additional downstream test files may appear after training succeeds;
        # every previously complete file must remain byte-identical.
        for relative, digest in contents.items():
            require(file_hash(Path(directory) / relative) == digest, f'Previously complete file changed: {directory}/{relative}')
    for row in journal['adopted_archives']:
        require(tree_hashes(Path(row['destination'])) == row['files_sha256'], 'Prior archived evidence changed')


def archive(campaign, cfg, name, amendment_sha256, dry_run=False):
    destination = campaign / 'failed_attempts' / f'{name}_attempt1_R203F'
    journal_path = destination / 'journal.json'
    if journal_path.exists():
        journal = read(journal_path)
        require(journal['name'] == name and journal['amendment_sha256'] == amendment_sha256, 'Archive identity differs')
        preserve_check(journal)
        if journal['status'] == 'complete':
            for row in journal['moves']:
                require(tree_hashes(Path(row['destination'])) == row['files_sha256'], 'Archived unit changed')
            return journal
    else:
        require(not destination.exists(), 'R203F archive exists without journal')
        receipt, log, hashes = original_evidence(campaign, name)
        require(not completion_path(campaign, JOBS[name]).exists(), 'Original job already completed')
        parts = (train_units(campaign, cfg, name, hashes[str(campaign / 'jobs' / f'{name}_attempt1/receipt.json')])
                 if JOBS[name]['queue'] == 'train' else test_units(campaign, cfg, name, log))
        moves, adopted, preserved, inputs = parts
        hashes.update(inputs)
        journal = {'name': name, 'amendment_sha256': amendment_sha256, 'created_at_utc': now(), 'status': 'planned',
                   'original_receipt': receipt, 'immutable_inputs_sha256': hashes, 'preserved_completed_units': preserved,
                   'adopted_archives': adopted, 'moves': [dict(row, destination=str(destination / row['relative_destination']),
                                                            status='planned', events=[]) for row in moves],
                   'resume_training_steps': False, 'concatenate_predictions': False}
    if dry_run:
        return journal
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(journal_path, journal)
    for row in journal['moves']:
        source, target = Path(row['source']), Path(row['destination'])
        if not source.exists() and target.exists():
            require(tree_hashes(target) == row['files_sha256'], 'Rename recovery inventory differs')
            row['events'].append({'event': 'rename_verified_after_restart', 'at_utc': now()})
        else:
            require(source.exists() and not target.exists() and tree_hashes(source) == row['files_sha256'],
                    'Archive source/destination ambiguous or evidence changed')
            target.parent.mkdir(parents=True, exist_ok=True)
            row['status'] = 'rename_intent'
            row['events'].append({'event': 'rename_intent', 'source': str(source), 'destination': str(target), 'at_utc': now()})
            atomic_json(journal_path, journal)
            source.rename(target)
            row['events'].append({'event': 'rename_done', 'at_utc': now()})
        row['status'] = 'complete'
        atomic_json(journal_path, journal)
    preserve_check(journal)
    journal.update(status='complete', completed_at_utc=now())
    atomic_json(journal_path, journal)
    return journal


def verify_completion(campaign, cfg, name, journal):
    spec = JOBS[name]
    marker = read(completion_path(campaign, spec))
    expected = {'protocol_sha256': file_hash(campaign / 'protocol.json'), 'dataset': 'fewnerd',
                'seed': spec['seed'], 'plan_version': cfg['plan_version']}
    if spec['rank'] is not None:
        expected['rank'] = spec['rank']
    require(marker.get('status') == 'complete' and marker.get('identity') == expected, 'Retry completion identity differs')
    if spec['queue'] == 'train':
        scenes = read(Path(cfg['old_campaign']) / 'm0_data/fewnerd_manifest.json')['scenes']
        require(marker['models'] == len(scenes) and set(marker['deployment_sha256']) == set(scenes), 'Completed model set differs')
        for scene in scenes:
            path = campaign / 'rank_sweep/fewnerd' / f"seed_{spec['seed']}" / scene / 'i4'
            memory = read(path / 'train_memory.json')
            require(memory.get('status') == 'completed' and memory.get('completed_steps') == cfg['fewnerd_steps']
                    and all((path / filename).is_file() for filename in
                            ('train_metrics.json', 'train_config.json', 'deployment.json'))
                    and file_hash(path / 'deploy.pt') == marker['deployment_sha256'][scene], 'Retry model incomplete')
    else:
        # No score is used: all rows must be regenerated in each archived test unit.
        for move in journal['moves']:
            path = Path(move['source'])
            config = read(path / 'eval_config.json')
            ids = [json.loads(line)['example_id'] for line in (path / 'predictions.jsonl').read_text().splitlines()]
            require(ids == config['example_ids'] and len(ids) == move['registered_examples']
                    and read(path / 'metrics.json')['samples'] == len(ids), 'Regenerated test unit incomplete')
    preserve_check(journal)


class State:
    def __init__(self, directory, amendment_sha256, names):
        self.directory, self.lock = directory, threading.RLock()
        path = directory / 'state.json'
        self.value = read(path) if path.exists() else {'id': 'R203F', 'amendment_sha256': amendment_sha256,
            'started_at_utc': now(), 'jobs': {name: {'status': 'pending', 'attempt': 2, **JOBS[name]} for name in names}}
        require(self.value['amendment_sha256'] == amendment_sha256, 'Retry state belongs to another amendment')
        self.value['dispatcher_pid'] = os.getpid()
        self.update()

    def update(self, name=None, **fields):
        with self.lock:
            if name is not None:
                self.value['jobs'][name].update(fields)
            self.value['updated_at_utc'] = now()
            atomic_json(self.directory / 'state.json', self.value)

    def job(self, name):
        with self.lock:
            return dict(self.value['jobs'][name])


def watch(campaign, cfg, name, journal, state, process=None):
    spec = JOBS[name]
    gpu, peak = (2, 12544) if spec['queue'] == 'train' else (3, 15360)
    path = campaign / 'jobs' / f'{name}_attempt2/receipt.json'
    while True:
        receipt = read(path) if path.exists() else None
        if receipt:
            require(receipt.get('gpu') == gpu and receipt.get('peak_mib') == peak and receipt.get('margin_mib') == 1024
                    and receipt.get('argv') == command(campaign, spec, journal['original_receipt']['argv'][0]),
                    'Attempt2 command/resource differs')
            state.update(name, status=receipt['status'], receipt=str(path), wrapper_pid=receipt.get('wrapper_pid'),
                         child_pid=receipt.get('child_pid'))
            if receipt['status'] == 'completed':
                require(receipt.get('exit_code') == 0, 'Completed receipt has nonzero exit')
                verify_completion(campaign, cfg, name, journal)
                state.update(name, status='completed', finished_at_utc=now(), receipt_sha256=file_hash(path))
                return
            if receipt['status'] == 'failed':
                raise RuntimeError(f'Attempt2 failed; stop {spec["queue"]} queue, no attempt3: {path}')
        active = process.poll() is None if process else any(live(pid) for pid in (
            [receipt.get('wrapper_pid'), receipt.get('child_pid')] if receipt else [state.job(name).get('wrapper_pid')]))
        require(active, 'Attempt2 exited without a successful receipt')
        time.sleep(5)


def queue(campaign, cfg, kind, names, amendment_sha256, state, poll_seconds):
    current = None
    gpu, peak = (2, 12544) if kind == 'train' else (3, 15360)
    try:
        for name in names:
            current = name
            journal = archive(campaign, cfg, name, amendment_sha256)
            path = campaign / 'jobs' / f'{name}_attempt2/receipt.json'
            state.update(name, archive_journal=str(campaign / 'failed_attempts' / f'{name}_attempt1_R203F/journal.json'))
            if path.exists() or live(state.job(name).get('wrapper_pid')):
                watch(campaign, cfg, name, journal, state)
                continue
            require(not path.parent.exists(), 'Attempt2 directory exists without a receipt')
            state.update(name, status='waiting_for_admission', gpu=gpu, required_mib=peak + 1024)
            while True:
                with (campaign / 'jobs' / f'gpu_{gpu}.lock').open('a') as gpu_lock:
                    fcntl.flock(gpu_lock, fcntl.LOCK_EX)
                    free, unreserved = available_memory(campaign, gpu)
                    state.update(name, free_mib=free, unreserved_mib=unreserved, last_memory_check_utc=now())
                    if unreserved >= peak + 1024:
                        preserve_check(journal)
                        python = journal['original_receipt']['argv'][0]
                        argv = [python, str(ROOT / 'scripts/run_supplement_job.py'), '--campaign', str(campaign),
                                '--name', f'{name}_attempt2', '--gpu', str(gpu), '--peak-mib', str(peak),
                                '--margin-mib', '1024', '--', *command(campaign, JOBS[name], python)]
                        env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                                   SCFC_CUDA_TRAIN_PEAK_MIB='12544', SCFC_CUDA_EVAL_PEAK_MIB='15360')
                        with (state.directory / f'{name}_attempt2.log').open('a') as log:
                            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                        state.update(name, status='wrapper_started', wrapper_pid=process.pid, wrapper_argv=argv,
                                     admitted_at_utc=now(), admission_free_mib=free, admission_unreserved_mib=unreserved)
                        fcntl.flock(gpu_lock, fcntl.LOCK_UN)
                        break
                print(json.dumps({'event': 'waiting_for_admission', 'job': name, 'gpu': gpu,
                                  'unreserved_mib': unreserved, 'required_mib': peak + 1024, 'at_utc': now()}), flush=True)
                time.sleep(poll_seconds)
            watch(campaign, cfg, name, journal, state, process)
        return {'status': 'complete', 'queue': kind, 'finished_at_utc': now()}
    except Exception as error:
        if current:
            state.update(current, status='failed', error=repr(error), finished_at_utc=now())
        return {'status': 'failed', 'queue': kind, 'failed_job': current, 'error': repr(error),
                'remaining_jobs_not_launched': [name for name in names if state.job(name)['status'] == 'pending'],
                'attempt3_allowed': False, 'finished_at_utc': now()}


def run(campaign, dry_run=False, poll_seconds=5):
    campaign = campaign.resolve()
    cfg = configuration(campaign)
    amendment, digest = verify_amendment(campaign, cfg)
    require(0 < poll_seconds <= 60, 'poll-seconds must be in (0, 60]')
    names = amendment['approved_jobs']
    if dry_run:
        return {'status': 'dry_run', 'resource': RESOURCE, 'amendment_sha256': digest,
                'jobs': [archive(campaign, cfg, name, digest, dry_run=True) for name in names]}
    directory = campaign / 'dispatch/remaining_retry'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = State(directory, digest, names)
        with ThreadPoolExecutor(max_workers=2) as executor:
            pending = [executor.submit(queue, campaign, cfg, kind, [name for name in names if JOBS[name]['queue'] == kind],
                                       digest, state, poll_seconds) for kind in ('train', 'test')]
            results = [future.result() for future in pending]
        completion = {'status': 'complete' if all(row['status'] == 'complete' for row in results) else 'failed',
                      'finished_at_utc': now(), 'amendment_sha256': digest, 'queues': results,
                      'jobs': state.value['jobs'], 'attempt3_allowed': False}
        atomic_json(directory / 'completion.json', completion)
        return completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--poll-seconds', type=float, default=5)
    args = parser.parse_args()
    result = run(args.campaign, args.dry_run, args.poll_seconds)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return int(result['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
