"""R203D: explicitly approved whole-scene OOM recovery on physical GPU 2 only.

No training step is resumed. Only failed scene directories with an OOM record
and no deploy/train_fp32 weights are moved; completed scenes and original job
receipts remain intact. Only attempt2 is allowed. Memory admission waits
indefinitely before creating the unchanged job wrapper, one job at a time.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scfc_lora.review_supplement.common import configuration, now, read  # noqa: E402
from scfc_lora.supplement.data import load_scene_manifest  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json, examples_hash, file_hash, stable_seed  # noqa: E402
from scripts.run_supplement_job import available_memory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APPROVED = {f'fewnerd_i2_s{seed}_train': seed for seed in (42, 123, 2026)}
RESOURCE = {'gpu': 2, 'peak_mib': 12544, 'margin_mib': 1024, 'max_attempt': 2, 'serial': True}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def live(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        # Zombies are exited; never signal or otherwise alter an existing process.
        state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].strip().split()[0]
        return state != 'Z'
    except FileNotFoundError:
        return False


def verify_amendment(campaign, cfg):
    path = campaign / 'execution_amendments/R203D.json'
    amendment = read(path)
    require(amendment.get('id') == 'R203D', 'R203D amendment required')
    require(amendment.get('new_file_sha256', {}).get(str(Path(__file__).resolve())) == file_hash(Path(__file__)),
            'R203D must bind this exact recovery script')
    for filename, digest in amendment['new_file_sha256'].items():
        require(file_hash(Path(filename)) == digest, f'R203D new file changed: {filename}')
    for field, filename in (('original_protocol_sha256', 'protocol.json'), ('original_m0_sha256', 'm0_frozen.json')):
        require(amendment.get(field) == file_hash(campaign / filename), f'R203D original identity differs: {filename}')
    names = amendment.get('approved_jobs', [])
    require(isinstance(names, list) and len(names) == len(APPROVED) and set(names) == set(APPROVED),
            'R203D must explicitly name exactly the three approved failed training jobs')
    require(amendment.get('resource_override') == RESOURCE, 'Unapproved R203D resource/attempt override')
    require(2 in cfg['allowed_gpus'] and cfg['worker_margin_mib'] == 1024
            and 2 in cfg['rank_sweep']['fewnerd'], 'Frozen campaign does not permit this resource/configuration')
    # The successful seed13 run supplies the already-observed GPU2 training witness.
    witness_receipt = campaign / 'jobs/fewnerd_i2_s13_train_attempt1/receipt.json'
    witness_marker = campaign / 'rank_sweep/fewnerd/seed_13/i2_train_complete.json'
    receipt, marker = read(witness_receipt), read(witness_marker)
    require(receipt.get('status') == 'completed' and receipt.get('exit_code') == 0 and receipt.get('gpu') == 2,
            'GPU2 seed13 successful training witness missing')
    identity = marker.get('identity', {})
    require(marker.get('status') == 'complete' and marker.get('models') == 11
            and identity.get('protocol_sha256') == amendment['original_protocol_sha256']
            and identity.get('dataset') == 'fewnerd' and identity.get('seed') == 13 and identity.get('rank') == 2,
            'GPU2 witness completion is not the same frozen Few-NERD I2 experiment')
    return amendment, {'amendment_sha256': file_hash(path),
                       'witness_receipt_sha256': file_hash(witness_receipt),
                       'witness_marker_sha256': file_hash(witness_marker)}


def worker_argv(campaign, seed, python):
    return [python, '-u', '-m', 'scfc_lora.review_supplement.worker', '--campaign', str(campaign),
            '--stage', 'rank-train', '--dataset', 'fewnerd', '--seed', str(seed), '--rank', '2']


def tree_hashes(directory):
    require(directory.is_dir() and not directory.is_symlink(), f'Unsafe or absent scene directory: {directory}')
    entries = list(directory.rglob('*'))
    require(not any(path.is_symlink() for path in entries), f'Symlink in scene archive: {directory}')
    return {str(path.relative_to(directory)): file_hash(path) for path in sorted(entries) if path.is_file()}


def validate_train_config(path, cfg, seed, scene, samples):
    previous = read(path)
    expected = {key: cfg[key] for key in ('model_path', 'alpha', 'dropout', 'lr', 'train_batch', 'max_length')}
    expected.update(rank=2, steps=cfg['fewnerd_steps'], seed=stable_seed('fewnerd', scene, 'i2', seed),
                    input_samples=len(samples))
    require(all(previous.get(key) == val for key, val in expected.items()), f'Frozen training config differs: {path}')
    identity = previous['identity']
    require(identity.get('dataset') == 'fewnerd' and identity.get('scene') == scene
            and identity.get('candidate') == 'i2' and identity.get('examples_sha256') == examples_hash(samples)
            and identity.get('prompt_target_sha256') == file_hash(ROOT / 'scfc_lora/span_prompt.py'),
            f'Frozen training examples/prompt identity differs: {path}')


def inspect_failure(campaign, cfg, name, scenes):
    require(name in APPROVED, 'Job is outside the approved R203D list')
    seed = APPROVED[name]
    receipt_path = campaign / 'jobs' / f'{name}_attempt1/receipt.json'
    receipt = read(receipt_path)
    require(receipt.get('status') == 'failed' and receipt.get('exit_code') not in (None, 0)
            and receipt.get('gpu') == 1, f'Original job is not the approved failed GPU1 run: {name}')
    require(not any(live(receipt.get(key)) for key in ('wrapper_pid', 'child_pid')), f'Original job is still live: {name}')
    argv = receipt.get('argv', [])
    require(bool(argv) and argv == worker_argv(campaign, seed, argv[0]) and Path(argv[0]).is_file(),
            f'Original worker command differs: {name}')
    base = campaign / 'rank_sweep/fewnerd' / f'seed_{seed}'
    require(not (base / 'i2_train_complete.json').exists(), f'Job already has a completion marker: {name}')
    failures, preserved = [], {}
    for scene in sorted(scenes):
        directory = base / scene / 'i2'
        if not directory.exists():
            continue
        validate_train_config(directory / 'train_config.json', cfg, seed, scene, scenes[scene]['train'])
        memory = read(directory / 'train_memory.json')
        weights = [(directory / filename).exists() for filename in ('deploy.pt', 'train_fp32.pt')]
        if any(weights):
            require(all(weights) and memory.get('status') == 'completed'
                    and memory.get('completed_steps') == cfg['fewnerd_steps']
                    and (directory / 'train_metrics.json').is_file(),
                    f'Partially saved weights require manual investigation: {directory}')
            preserved[str(directory)] = tree_hashes(directory)
            continue
        require(memory.get('status') == 'failed' and memory.get('error_type') == 'OutOfMemoryError',
                f'Incomplete scene is not an OutOfMemoryError: {directory}')
        steps = memory.get('completed_steps')
        require(steps is None or (isinstance(steps, int) and not isinstance(steps, bool) and steps >= 0),
                f'Invalid completed_steps: {directory}')
        failures.append({'scene': scene, 'source': str(directory), 'files_sha256': tree_hashes(directory),
                         'completed_steps_present': 'completed_steps' in memory, 'completed_steps': steps,
                         'memory_record': memory, 'resume_training_steps': False})
    require(bool(failures), f'No verified weight-free OOM scene to archive: {name}')
    return {'name': name, 'seed': seed, 'receipt_path': str(receipt_path),
            'receipt_sha256': file_hash(receipt_path), 'original_receipt': receipt,
            'failed_scenes': failures, 'preserved_completed_scenes': preserved}


def verify_preserved(journal):
    require(file_hash(Path(journal['receipt_path'])) == journal['receipt_sha256'], 'Original failed receipt changed')
    for directory, expected in journal['preserved_completed_scenes'].items():
        require(tree_hashes(Path(directory)) == expected, f'Previously completed scene changed: {directory}')


def archive_failure(campaign, cfg, name, scenes, amendment_sha256, *, dry_run=False):
    destination = campaign / 'failed_attempts' / f'{name}_attempt1_oom'
    journal_path = destination / 'journal.json'
    if journal_path.exists():
        journal = read(journal_path)
        require(journal['name'] == name and journal['amendment_sha256'] == amendment_sha256,
                'Archive journal belongs to another job or amendment')
        verify_preserved(journal)
        if journal['status'] == 'complete':
            for move in journal['moves']:
                require(tree_hashes(Path(move['destination'])) == move['files_sha256'], 'Archived OOM evidence changed')
            return journal
    else:
        require(not destination.exists(), f'Archive exists without its journal: {destination}')
        inspected = inspect_failure(campaign, cfg, name, scenes)
        journal = {**inspected, 'amendment_sha256': amendment_sha256, 'status': 'planned',
                   'created_at_utc': now(), 'moves': []}
        for failure in inspected['failed_scenes']:
            journal['moves'].append(dict(source=failure['source'],
                destination=str(destination / failure['scene'] / 'i2'),
                files_sha256=failure['files_sha256'], status='planned', events=[]))
    if dry_run:
        return journal
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(journal_path, journal)
    for move in journal['moves']:
        source, target = Path(move['source']), Path(move['destination'])
        if not source.exists() and target.exists():
            require(tree_hashes(target) == move['files_sha256'], 'Recovered rename destination differs')
            move['events'].append({'event': 'rename_verified_after_restart', 'at_utc': now()})
        else:
            require(source.exists() and not target.exists(), f'Ambiguous archive source/destination: {source}')
            require(not any((source / filename).exists() for filename in ('deploy.pt', 'train_fp32.pt')),
                    f'Weights appeared in an incomplete scene: {source}')
            require(tree_hashes(source) == move['files_sha256'], f'Failed scene changed before archival: {source}')
            target.parent.mkdir(parents=True, exist_ok=True)
            move['status'] = 'rename_intent'
            move['events'].append({'event': 'rename_intent', 'source': str(source), 'destination': str(target), 'at_utc': now()})
            atomic_json(journal_path, journal)
            source.rename(target)
            move['events'].append({'event': 'rename_done', 'at_utc': now()})
        move['status'] = 'complete'
        atomic_json(journal_path, journal)
    verify_preserved(journal)
    journal.update(status='complete', completed_at_utc=now())
    atomic_json(journal_path, journal)
    return journal


def validate_success(campaign, cfg, name, journal, scenes):
    seed = APPROVED[name]
    base = campaign / 'rank_sweep/fewnerd' / f'seed_{seed}'
    completed = read(base / 'i2_train_complete.json')
    expected = {'protocol_sha256': file_hash(campaign / 'protocol.json'), 'dataset': 'fewnerd',
                'seed': seed, 'plan_version': cfg['plan_version'], 'rank': 2}
    require(completed.get('status') == 'complete' and completed.get('identity') == expected
            and completed.get('models') == len(scenes) and set(completed['deployment_sha256']) == set(scenes),
            'Retry completion marker has wrong identity/model inventory')
    for scene in sorted(scenes):
        directory = base / scene / 'i2'
        validate_train_config(directory / 'train_config.json', cfg, seed, scene, scenes[scene]['train'])
        memory = read(directory / 'train_memory.json')
        require(memory['status'] == 'completed' and memory['completed_steps'] == cfg['fewnerd_steps']
                and (directory / 'train_fp32.pt').is_file() and (directory / 'train_metrics.json').is_file()
                and file_hash(directory / 'deploy.pt') == completed['deployment_sha256'][scene],
                f'Retry model incomplete or changed: {scene}')
    verify_preserved(journal)
    return completed


def save_state(directory, state):
    state['updated_at_utc'] = now()
    atomic_json(directory / 'state.json', state)


def watch_attempt(campaign, cfg, name, journal, scenes, state, directory, process=None):
    receipt_path = campaign / 'jobs' / f'{name}_attempt2/receipt.json'
    while True:
        receipt = read(receipt_path) if receipt_path.is_file() else None
        if receipt is not None:
            require(receipt.get('gpu') == 2 and receipt.get('peak_mib') == 12544
                    and receipt.get('margin_mib') == 1024
                    and receipt.get('argv') == journal['original_receipt']['argv'],
                    'Attempt2 identity/resources differ')
            state['jobs'][name].update(status=receipt['status'], receipt=str(receipt_path),
                                      wrapper_pid=receipt.get('wrapper_pid'), child_pid=receipt.get('child_pid'))
            save_state(directory, state)
            if receipt['status'] == 'completed':
                require(receipt.get('exit_code') == 0, 'Completed retry has nonzero exit')
                validate_success(campaign, cfg, name, journal, scenes)
                state['jobs'][name].update(status='completed', finished_at_utc=now(), receipt_sha256=file_hash(receipt_path))
                save_state(directory, state)
                return
            if receipt['status'] == 'failed':
                raise RuntimeError(f'Attempt2 failed; no attempt3 permitted: {receipt_path}')
        running = process.poll() is None if process is not None else any(
            live(pid) for pid in ([receipt.get('wrapper_pid'), receipt.get('child_pid')] if receipt
                                  else [state['jobs'][name].get('wrapper_pid')]))
        if not running:
            raise RuntimeError(f'Attempt2 exited without a successful receipt: {name}')
        time.sleep(5)


def run(campaign, *, dry_run=False, poll_seconds=5):
    campaign = campaign.resolve()
    cfg = configuration(campaign)  # verifies the unchanged protocol and all frozen code.
    amendment, evidence = verify_amendment(campaign, cfg)
    require(0 < poll_seconds <= 60, 'poll-seconds must be in (0, 60]')
    scenes = load_scene_manifest(Path(cfg['old_campaign']) / 'm0_data/fewnerd_manifest.json')
    if dry_run:
        return {'status': 'dry_run', 'resource': RESOURCE, 'evidence': evidence,
                'jobs': [archive_failure(campaign, cfg, name, scenes, evidence['amendment_sha256'], dry_run=True)
                         for name in amendment['approved_jobs']]}
    directory = campaign / 'dispatch/oom_retry'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = directory / 'state.json'
        if state_path.exists():
            state = read(state_path)
            require(state['evidence']['amendment_sha256'] == evidence['amendment_sha256'], 'Retry state amendment changed')
        else:
            state = {'id': 'R203D', 'started_at_utc': now(), 'evidence': evidence, 'resource': RESOURCE,
                     'jobs': {name: {'status': 'pending', 'seed': APPROVED[name], 'attempt': 2}
                              for name in amendment['approved_jobs']}}
        state['dispatcher_pid'] = os.getpid()
        save_state(directory, state)
        current = None
        try:
            for name in amendment['approved_jobs']:
                current = name
                journal = archive_failure(campaign, cfg, name, scenes, evidence['amendment_sha256'])
                state['jobs'][name]['archive_journal'] = str(campaign / 'failed_attempts' / f'{name}_attempt1_oom/journal.json')
                receipt_path = campaign / 'jobs' / f'{name}_attempt2/receipt.json'
                if receipt_path.exists():
                    watch_attempt(campaign, cfg, name, journal, scenes, state, directory)
                    continue
                prior_pid = state['jobs'][name].get('wrapper_pid')
                if live(prior_pid):
                    watch_attempt(campaign, cfg, name, journal, scenes, state, directory)
                    continue
                require(not receipt_path.parent.exists(), f'Attempt2 directory exists without receipt: {receipt_path.parent}')
                state['jobs'][name].update(status='waiting_for_admission', gpu=2)
                save_state(directory, state)
                # No wrapper, new job directory, or GPU process exists while this loop waits.
                while True:
                    with (campaign / 'jobs/gpu_2.lock').open('a') as gpu_lock:
                        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
                        free, unreserved = available_memory(campaign, 2)
                        state['jobs'][name].update(last_memory_check_utc=now(), free_mib=free, unreserved_mib=unreserved,
                                                  required_mib=12544 + 1024)
                        save_state(directory, state)
                        if unreserved >= 12544 + 1024:
                            verify_preserved(journal)
                            command = [journal['original_receipt']['argv'][0], str(ROOT / 'scripts/run_supplement_job.py'),
                                '--campaign', str(campaign), '--name', f'{name}_attempt2', '--gpu', '2',
                                '--peak-mib', '12544', '--margin-mib', '1024', '--', *journal['original_receipt']['argv']]
                            env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                                       SCFC_CUDA_TRAIN_PEAK_MIB='12544')
                            with (directory / f'{name}_attempt2.log').open('a') as log:
                                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                            state['jobs'][name].update(status='wrapper_started', wrapper_pid=process.pid,
                                                      wrapper_argv=command, admitted_at_utc=now(),
                                                      admission_free_mib=free, admission_unreserved_mib=unreserved)
                            save_state(directory, state)
                            # Frozen wrapper rechecks admission under the same lock; new external
                            # allocation can still race this observation. Any wrapper failure stops.
                            fcntl.flock(gpu_lock, fcntl.LOCK_UN)
                            break
                    print(json.dumps({'event': 'waiting_for_gpu2', 'job': name, 'unreserved_mib': unreserved,
                                      'required_mib': 13568, 'at_utc': now()}), flush=True)
                    time.sleep(poll_seconds)
                watch_attempt(campaign, cfg, name, journal, scenes, state, directory, process)
            completion = {'status': 'complete', 'finished_at_utc': now(), 'evidence': evidence,
                          'jobs': state['jobs'], 'attempt3_allowed': False}
            atomic_json(directory / 'completion.json', completion)
            return completion
        except Exception as error:
            if current is not None:
                state['jobs'][current].update(status='failed', error=repr(error), finished_at_utc=now())
            save_state(directory, state)
            completion = {'status': 'failed', 'finished_at_utc': now(), 'failed_job': current,
                          'error': repr(error), 'jobs': state['jobs'], 'evidence': evidence,
                          'attempt3_allowed': False, 'remaining_jobs_not_launched': [
                              name for name, row in state['jobs'].items() if row['status'] == 'pending']}
            atomic_json(directory / 'completion.json', completion)
            return completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--poll-seconds', type=float, default=5)
    args = parser.parse_args()
    result = run(args.campaign, dry_run=args.dry_run, poll_seconds=args.poll_seconds)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return int(result['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
