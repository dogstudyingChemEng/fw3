"""Persist one supplemental worker's command, GPU binding, log and exit receipt."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def outstanding_reservation(records, usage, gpu):
    """Subtract only our admitted workers' not-yet-materialized peak memory."""
    return sum(max(0, row['peak_mib'] - usage.get(row['child_pid'], 0))
               for row in records if row.get('status') == 'running'
               and row['gpu'] == gpu and Path(f"/proc/{row['child_pid']}").exists())


def available_memory(campaign, gpu):
    result = subprocess.run(['nvidia-smi', f'--id={gpu}',
            '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            check=True, capture_output=True, text=True, timeout=15)
    available = int(result.stdout.strip())
    result = subprocess.run(['nvidia-smi', f'--id={gpu}',
            '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            check=True, capture_output=True, text=True, timeout=15)
    usage = {int(parts[0]): int(parts[1]) for line in result.stdout.splitlines()
             if len(parts := line.split(',')) == 2 and parts[1].strip().isdigit()}
    records = [json.loads(path.read_text()) for path in (campaign / 'jobs').glob('*/receipt.json')]
    return available, available - outstanding_reservation(records, usage, gpu)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--gpu', type=int, choices=range(4), required=True)
    parser.add_argument('--peak-mib', type=int, default=15360)
    parser.add_argument('--margin-mib', type=int, default=1024)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or not args.name.replace('_', '').replace('-', '').isalnum():
        parser.error('Provide an alphanumeric job name and a command after --')
    if args.peak_mib <= 0 or args.margin_mib < 0:
        parser.error('Invalid memory budget')
    directory = args.campaign.resolve() / 'jobs' / args.name
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'job.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_path = directory / 'receipt.json'
        if record_path.exists():
            raise FileExistsError('Use a new attempt name after inspecting the prior receipt')
        record = {'status': 'waiting_for_memory', 'created_utc': now(),
                  'wrapper_pid': os.getpid(), 'gpu': args.gpu, 'argv': command,
                  'cwd': str(Path.cwd()), 'peak_mib': args.peak_mib,
                  'margin_mib': args.margin_mib}
        write(record_path, record)
        deadline = time.monotonic() + 600
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu),
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       SCFC_CUDA_PEAK_MIB=str(args.peak_mib),
                       SCFC_CUDA_MARGIN_MIB=str(args.margin_mib))
            with (directory / 'worker.log').open('x') as log:
                with (directory.parent / f'gpu_{args.gpu}.lock').open('a') as gpu_lock:
                    while True:
                        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
                        available, unreserved = available_memory(args.campaign.resolve(), args.gpu)
                        if unreserved >= args.peak_mib + args.margin_mib:
                            child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                            record.update(status='running', child_pid=child.pid, started_utc=now(),
                                          initial_free_mib=available, initial_unreserved_mib=unreserved)
                            write(record_path, record)
                            fcntl.flock(gpu_lock, fcntl.LOCK_UN)
                            break
                        fcntl.flock(gpu_lock, fcntl.LOCK_UN)
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Insufficient unreserved memory before launch')
                        time.sleep(5)
                code = child.wait()
            record.update(status='completed' if code == 0 else 'failed', exit_code=code)
        except Exception as exc:
            record.update(status='failed', error=repr(exc), exit_code=1)
        record['finished_utc'] = now()
        write(record_path, record)
        print(json.dumps(record), flush=True)
        return record['exit_code']


if __name__ == '__main__':
    sys.exit(main())
