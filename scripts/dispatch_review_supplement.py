"""Memory-admitted, dependency-aware local dispatcher for the frozen review plan."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scfc_lora.review_supplement.common import configuration, now, read  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json  # noqa: E402
from scripts.run_supplement_job import available_memory  # noqa: E402


def build_jobs(campaign, cfg):
    python = sys.executable
    worker = [python, '-u', '-m', 'scfc_lora.review_supplement.worker', '--campaign', str(campaign)]
    cpu = [python, '-u', '-m', 'scfc_lora.review_supplement.campaign', '--campaign', str(campaign)]
    jobs = []
    def add(name, command, marker, dependencies=(), stage=None):
        jobs.append({'name': name, 'argv': command, 'marker': str(marker),
                     'dependencies': list(dependencies), 'stage': stage,
                     'peak_mib': cfg['stage_peak_mib'].get(stage, 0)})
    add('b1_counterfactual_freeze', cpu + ['--stage', 'counterfactual-freeze'],
        campaign / 'counterfactual' / 'freeze_complete.json')
    add('b1_bootstrap', cpu + ['--stage', 'statistics'], campaign / 'statistics' / 'bootstrap_complete.json')
    for seed in cfg['crossner_seeds']:
        name = f'dare_build_s{seed}'
        out = campaign / 'dare' / f'seed_{seed}'
        args = ['--seed', str(seed)]
        add(name, worker + ['--stage', 'dare-build'] + args, out / 'build_complete.json', stage='dare-build')
        add(f'dare_dev_s{seed}', worker + ['--stage', 'dare-dev'] + args,
            out / 'val_complete.json', (name,), 'dare-dev')
    for dataset in ('crossner', 'fewnerd'):
        for rank in cfg['rank_sweep'][dataset]:
            for seed in cfg[f'{dataset}_seeds']:
                name = f'{dataset}_i{rank}_s{seed}'
                out = campaign / 'rank_sweep' / dataset / f'seed_{seed}'
                args = ['--dataset', dataset, '--seed', str(seed), '--rank', str(rank)]
                add(name + '_train', worker + ['--stage', 'rank-train'] + args,
                    out / f'i{rank}_train_complete.json', stage='rank-train')
                add(name + '_test', worker + ['--stage', 'rank-test'] + args,
                    out / f'i{rank}_test_complete.json', (name + '_train',), 'rank-test')
    for seed in cfg['fewnerd_seeds']:
        add(f'gap_fewnerd_s{seed}', worker + ['--stage', 'gap-test', '--dataset', 'fewnerd', '--seed', str(seed)],
            campaign / 'postreview_predictions' / 'fewnerd' / f'seed_{seed}' / 'test_complete.json',
            ('b1_counterfactual_freeze',), 'gap-test')
    add('dare_freeze', cpu + ['--stage', 'dare-freeze'], campaign / 'dare' / 'test_freeze.json',
        tuple(f'dare_dev_s{s}' for s in cfg['crossner_seeds']))
    for seed in cfg['crossner_seeds']:
        add(f'dare_test_s{seed}', worker + ['--stage', 'dare-test', '--seed', str(seed)],
            campaign / 'dare' / f'seed_{seed}' / 'test_complete.json', ('dare_freeze',), 'dare-test')
    return jobs


def choose_gpu(campaign, job, cfg):
    candidates = []
    # Keep large-memory cards available for batch256; busy 40GB cards can train.
    preference = ([1, 2, 0, 3] if job['stage'] in ('rank-train', 'dare-build') else [0, 3, 2, 1])
    for gpu in preference:
        if gpu not in cfg['allowed_gpus']:
            continue
        _, unreserved = available_memory(campaign, gpu)
        if unreserved >= job['peak_mib'] + cfg['worker_margin_mib']:
            candidates.append(gpu)
    return candidates[0] if candidates else None


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', required=True, type=Path)
    parser.add_argument('--max-workers', type=int, default=8)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    cfg = configuration(campaign)
    jobs = build_jobs(campaign, cfg)
    out = campaign / 'dispatch'
    out.mkdir(exist_ok=True)
    if args.dry_run:
        print({'jobs': len(jobs), 'gpu_jobs': sum(j['stage'] is not None for j in jobs),
               'names': [j['name'] for j in jobs]})
        return
    with (out / 'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(out / 'registered_jobs.json', {'protocol': cfg, 'jobs': jobs})
        states = {j['name']: {'status': 'pending'} for j in jobs}
        processes = {}
        handles = {}
        last_print = 0
        while True:
            for name, process in list(processes.items()):
                code = process.poll()
                if code is None:
                    continue
                handles.pop(name).close()
                del processes[name]
                job = next(j for j in jobs if j['name'] == name)
                state = states[name]
                state.update(status='completed' if code == 0 and Path(job['marker']).is_file() else 'failed',
                             exit_code=code, finished_at_utc=now())
            for job in jobs:
                name = job['name']
                if states[name]['status'] != 'pending':
                    continue
                if any(states[dep]['status'] in {'failed', 'blocked_dependency'} for dep in job['dependencies']):
                    states[name] = {'status': 'blocked_dependency', 'dependencies': job['dependencies']}
                    continue
                if not all(states[dep]['status'] == 'completed' for dep in job['dependencies']):
                    continue
                receipt_path = campaign / 'jobs' / (name + '_attempt1') / 'receipt.json'
                if job['stage'] and receipt_path.exists():
                    receipt = read(receipt_path)
                    if receipt['status'] == 'completed' and Path(job['marker']).exists():
                        states[name] = {'status': 'completed', 'prior_receipt': str(receipt_path)}
                        continue
                    if receipt['status'] == 'running' and Path(f"/proc/{receipt['child_pid']}").exists():
                        # Never duplicate an existing live worker after a dispatcher restart.
                        continue
                    states[name] = {'status': 'failed', 'prior_receipt': str(receipt_path),
                                    'reason': 'Inspect prior attempt and archive failed unit before explicit retry'}
                    continue
                if Path(job['marker']).exists():
                    states[name] = {'status': 'completed', 'prior_marker': job['marker']}
                    continue
                if len(processes) >= args.max_workers:
                    break
                gpu = choose_gpu(campaign, job, cfg) if job['stage'] else None
                if job['stage'] and gpu is None:
                    continue
                command = job['argv']
                if job['stage']:
                    command = [sys.executable, 'scripts/run_supplement_job.py', '--campaign', str(campaign),
                               '--name', name + '_attempt1', '--gpu', str(gpu), '--peak-mib', str(job['peak_mib']),
                               '--margin-mib', str(cfg['worker_margin_mib']), '--'] + command
                log = (out / (name + '.log')).open('a')
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           env=dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4'))
                processes[name], handles[name] = process, log
                states[name] = {'status': 'running', 'pid': process.pid, 'gpu': gpu, 'started_at_utc': now()}
                # Allow wrapper reservation to become visible before admitting the next GPU task.
                if job['stage']:
                    deadline = time.monotonic() + 10
                    while not receipt_path.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(.1)
            atomic_json(out / 'state.json', {'updated_at_utc': now(), 'dispatcher_pid': os.getpid(), 'jobs': states})
            if time.monotonic() - last_print >= 60:
                counts = {state: sum(v['status'] == state for v in states.values())
                          for state in ('pending', 'running', 'completed', 'failed', 'blocked_dependency')}
                print(now(), counts, flush=True)
                last_print = time.monotonic()
            if not processes and not any(v['status'] == 'pending' for v in states.values()):
                break
            time.sleep(5)
        failed = [name for name, row in states.items() if row['status'] != 'completed']
        atomic_json(out / 'completion.json', {'status': 'failed' if failed else 'complete',
                                            'finished_at_utc': now(), 'failed_jobs': failed})
        return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
