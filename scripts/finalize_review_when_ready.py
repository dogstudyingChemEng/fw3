"""Wait for the registered GPU queues, then run CPU-only final reporting once.

This post-freeze orchestrator never trains, evaluates a model, edits scientific
code, or retries failed stages. Its immutable launch receipt pins all executables.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
QUEUES = ('expandable', 'oom_retry', 'remaining_retry')


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if exclusive:
        with path.open('x') as stream:
            stream.write(text)
        return
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def pinned_inputs(campaign):
    paths = [Path(__file__).resolve(), ROOT / 'scripts/analyze_review_supplement.py',
             ROOT / 'scripts/review_cost_ledger.py', campaign / 'protocol.json',
             campaign / 'm0_frozen.json', campaign / 'dispatch/expandable/registered_jobs.json']
    return {str(path): sha(path) for path in paths}


def verify_pins(pins):
    for value, expected in pins.items():
        path = Path(value)
        require(path.is_file() and sha(path) == expected, f'Pinned input changed: {path}')


def registered_jobs(campaign):
    jobs = read(campaign / 'dispatch/expandable/registered_jobs.json')['jobs']
    require(isinstance(jobs, list) and len(jobs) == 55, 'Expected exactly 55 registered jobs')
    require(len({job['name'] for job in jobs}) == 55, 'Duplicate registered job names')
    return jobs


def prerequisites(campaign, jobs):
    evidence, waiting = {}, []
    for name in QUEUES:
        path = campaign / 'dispatch' / name / 'completion.json'
        if not path.is_file():
            waiting.append(str(path))
            continue
        value = read(path)
        require(value.get('status') == 'complete', f'Queue did not complete successfully: {path}')
        if 'jobs' in value:
            require(all(row.get('status') == 'completed' for row in value['jobs'].values()),
                    f'Queue completion contains unfinished jobs: {path}')
        evidence[str(path)] = sha(path)
    state_path = campaign / 'dispatch/expandable/state.json'
    state = read(state_path)
    expected = {job['name'] for job in jobs}
    require(set(state['jobs']) == expected, 'Expandable state differs from registered 55-job set')
    unfinished = {name: row.get('status') for name, row in state['jobs'].items()
                  if row.get('status') != 'completed'}
    if waiting:
        return {'status': 'waiting', 'missing_queue_completions': waiting,
                'job_status_counts': dict(Counter(row.get('status') for row in state['jobs'].values())),
                'unfinished_jobs': unfinished}
    require(not unfinished, f'Complete queues but unfinished jobs: {unfinished}')
    evidence[str(state_path)] = sha(state_path)
    protocol_sha = sha(campaign / 'protocol.json')
    for job in jobs:
        marker = Path(job['marker']).resolve()
        require(marker.is_relative_to(campaign), f'Marker outside campaign: {marker}')
        require(marker.is_file(), f'Completed job has no marker: {job["name"]}')
        value = read(marker)
        require('status' not in value or value['status'] == 'complete', f'Bad marker: {marker}')
        identity = value.get('identity', value)
        require('protocol_sha256' not in identity or identity['protocol_sha256'] == protocol_sha,
                f'Marker protocol mismatch: {marker}')
        evidence[str(marker)] = sha(marker)
        row = state['jobs'][job['name']]
        if 'receipt' in row:
            path = Path(row['receipt']).resolve()
            require(path.is_relative_to(campaign / 'jobs') and path.is_file(), f'Invalid receipt: {path}')
            receipt = read(path)
            require(receipt.get('status') == 'completed' and receipt.get('finished_utc'),
                    f'Completed job has nonterminal receipt: {path}')
            require(receipt.get('returncode', 0) == 0, f'Nonzero worker exit: {path}')
            evidence[str(path)] = sha(path)
    return {'status': 'ready', 'completed_jobs': 55, 'input_sha256': evidence}


def analysis_outputs(campaign):
    paths = [campaign / 'statistics/counterfactuals.json', campaign / 'tables/reporting_manifest.json']
    paths += [campaign / 'tables' / f'{name}.json' for name in ('rank_sweep', 'dare')]
    paths += [campaign / 'tables' / f'{name}_{kind}.csv' for name in ('counterfactuals', 'rank_sweep', 'dare')
              for kind in ('populations', 'scenes')]
    return paths


def require_fresh_outputs(campaign):
    paths = analysis_outputs(campaign) + [campaign / 'cost_ledger.json']
    paths += list(campaign.glob('rank_sweep/*/deployments/**/manifest.json'))
    paths += list(campaign.glob('dare/deployments/**/manifest.json'))
    present = [str(path) for path in paths if path.exists()]
    require(not present, f'Refusing to overwrite existing reporting outputs: {present}')


def validate_analysis(campaign, pins):
    outputs = analysis_outputs(campaign)
    require(all(path.is_file() for path in outputs), 'Analysis omitted required outputs')
    for relative in ('statistics/counterfactuals.json', 'tables/rank_sweep.json',
                     'tables/dare.json', 'tables/reporting_manifest.json'):
        require(read(campaign / relative).get('status') == 'complete', f'Analysis is incomplete: {relative}')
    manifest = read(campaign / 'tables/reporting_manifest.json')
    require(manifest['script_sha256'] == pins[str(ROOT / 'scripts/analyze_review_supplement.py')],
            'Analysis script provenance differs')
    require(manifest['protocol_sha256'] == pins[str(campaign / 'protocol.json')],
            'Analysis protocol provenance differs')
    require(manifest['m0_frozen_sha256'] == pins[str(campaign / 'm0_frozen.json')],
            'Analysis M0 provenance differs')
    for path in outputs:
        if path.name != 'reporting_manifest.json':
            require(manifest['outputs_sha256'].get(str(path)) == sha(path), f'Output hash mismatch: {path}')
    return {str(path): sha(path) for path in outputs}


def run_stage(directory, name, command, state, pins):
    verify_pins(pins)
    log_path = directory / f'{name}.log'
    require(not log_path.exists(), f'Refusing to replace stage log: {log_path}')
    state.update(status='running', stage=name, updated_at_utc=now())
    state['stages'][name] = {'status': 'running', 'started_at_utc': now(), 'argv': command,
                             'log': str(log_path)}
    write(directory / 'state.json', state)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4',
                       MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false')
    with log_path.open('x') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        state['stages'][name]['pid'] = process.pid
        write(directory / 'state.json', state)
        returncode = process.wait()
    state['stages'][name].update(status='completed' if returncode == 0 else 'failed',
                                finished_at_utc=now(), returncode=returncode, log_sha256=sha(log_path))
    write(directory / 'state.json', state)
    require(returncode == 0, f'{name} failed with exit {returncode}; see {log_path}')
    verify_pins(pins)


def run(campaign, poll_seconds, dry_run=False):
    campaign = campaign.resolve()
    jobs, pins = registered_jobs(campaign), pinned_inputs(campaign)
    if dry_run:
        return {'status': 'dry_run', 'readiness': prerequisites(campaign, jobs), 'pinned_sha256': pins}
    directory = campaign / 'dispatch/cpu_finalize'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'orchestrator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch = {'started_at_utc': now(), 'pid': os.getpid(), 'campaign': str(campaign),
                  'pinned_sha256': pins, 'expected_job_names': sorted(job['name'] for job in jobs),
                  'cpu_only': True, 'automatic_retry': False, 'poll_seconds': poll_seconds}
        write(directory / 'launch_receipt.json', launch, exclusive=True)
        require(not (directory / 'completion.json').exists(), 'Completion already exists')
        state = {'status': 'waiting', 'pid': os.getpid(), 'started_at_utc': now(), 'stages': {}}
        try:
            require_fresh_outputs(campaign)
            while True:
                verify_pins(pins)
                readiness = prerequisites(campaign, jobs)
                state.update(readiness=readiness, updated_at_utc=now())
                write(directory / 'state.json', state)
                if readiness['status'] == 'ready':
                    break
                time.sleep(poll_seconds)
            # Capture all prerequisites before writing any formal reporting output.
            write(directory / 'prerequisites.json', readiness, exclusive=True)
            require_fresh_outputs(campaign)
            run_stage(directory, 'analysis', [sys.executable, str(ROOT / 'scripts/analyze_review_supplement.py'),
                      '--campaign', str(campaign), '--require-complete'], state, pins)
            output_sha256 = validate_analysis(campaign, pins)
            require(prerequisites(campaign, jobs)['status'] == 'ready', 'Prerequisites regressed')
            require(not (campaign / 'cost_ledger.json').exists(), 'Cost ledger already exists')
            run_stage(directory, 'cost_ledger', [sys.executable, str(ROOT / 'scripts/review_cost_ledger.py'),
                      '--campaign', str(campaign), '--output', str(campaign / 'cost_ledger.json'),
                      '--require-complete'], state, pins)
            ledger = read(campaign / 'cost_ledger.json')
            require(ledger.get('status') == 'counts_complete' and all(ledger['count_checks'].values()),
                    'Final cost ledger does not pass all counts')
            output_sha256[str(campaign / 'cost_ledger.json')] = sha(campaign / 'cost_ledger.json')
            state.update(status='complete', finished_at_utc=now(), output_sha256=output_sha256)
            write(directory / 'state.json', state)
            completion = dict(state, independent_scientific_audit='pending; not performed by this orchestrator')
            write(directory / 'completion.json', completion, exclusive=True)
            return completion
        except Exception as error:
            state.update(status='failed', finished_at_utc=now(), error=repr(error), traceback=traceback.format_exc())
            write(directory / 'state.json', state)
            write(directory / 'completion.json', state, exclusive=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=float, default=15)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    require(1 <= args.poll_seconds <= 60, 'Poll interval must be 1–60 seconds')
    result = run(args.campaign, args.poll_seconds, args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
