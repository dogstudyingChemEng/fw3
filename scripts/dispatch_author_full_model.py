"""Parallel CPU conversion and memory-admitted full-model GPU evaluation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scfc_lora.supplement.runtime import atomic_json, require_frozen  # noqa: E402


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--phase', choices=['build', 'dev'], required=True)
    parser.add_argument('--bf16-slots', default='1,2')
    parser.add_argument('--fp32-slots', default='0,3,3,3')
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    require_frozen(campaign)
    cfg = json.loads((campaign / 'protocol.json').read_text())
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    common = [sys.executable, '-u', '-m', 'scfc_lora.author_full_model.worker', '--campaign', str(campaign)]
    if args.phase == 'build':
        def build(seed):
            directory = campaign / 'build_jobs' / f'seed_{seed}'
            attempt = 1
            while (directory / f'attempt_{attempt}').exists():
                attempt += 1
            directory = directory / f'attempt_{attempt}'
            directory.mkdir(parents=True)
            command = common + ['--stage', 'build', '--seed', str(seed)]
            started = datetime.now(timezone.utc).isoformat()
            with (directory / 'worker.log').open('x') as stream:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            receipt = {'seed': seed, 'exit_code': result.returncode, 'argv': command,
                       'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat()}
            atomic_json(directory / 'receipt.json', receipt)
            return receipt
        with ThreadPoolExecutor(max_workers=3) as pool:
            receipts = list(pool.map(build, cfg['seeds']))
    else:
        queues = {dtype: Queue() for dtype in cfg['dtypes']}
        for dtype, tasks in queues.items():
            for method in cfg['methods']:
                for seed in cfg['seeds']:
                    path = campaign / f'seed_{seed}' / dtype / method['name'] / 'dev_complete.json'
                    if path.exists():
                        row = json.loads(path.read_text())
                        if row['status'] != 'complete' or row['identity']['dtype'] != dtype:
                            raise ValueError('Unexpected existing completion')
                    else:
                        tasks.put((seed, method['name']))
        slots = [('bfloat16', int(x)) for x in args.bf16_slots.split(',') if x]
        slots += [('float32', int(x)) for x in args.fp32_slots.split(',') if x]
        if any(gpu not in cfg['allowed_gpus'] for _, gpu in slots):
            raise ValueError('Unregistered GPU')
        if any(not queues[d].empty() and d not in {t for t, _ in slots} for d in queues):
            raise ValueError('Every pending precision requires a worker slot')

        def worker(slot):
            preferred_dtype, gpu = slot
            eligible = [preferred_dtype]
            if gpu in (0, 3):
                eligible += [d for d in cfg['dtypes'] if d != preferred_dtype]
            results = []
            while True:
                selected = None
                for dtype in eligible:
                    try:
                        selected = (dtype, *queues[dtype].get_nowait())
                        break
                    except Empty:
                        pass
                if selected is None:
                    return results
                dtype, seed, method = selected
                prefix = f'dev_{seed}_{dtype}_{method}_attempt'
                attempt = 1
                while (campaign / 'jobs' / f'{prefix}{attempt}').exists():
                    attempt += 1
                command = [sys.executable, str(ROOT / 'scripts/run_supplement_job.py'),
                           '--campaign', str(campaign), '--name', f'{prefix}{attempt}',
                           '--gpu', str(gpu), '--peak-mib', str(cfg['peak_mib'][dtype]),
                           '--margin-mib', str(cfg['margin_mib']), '--']
                command += common + ['--stage', 'dev', '--seed', str(seed), '--dtype', dtype, '--method', method]
                result = subprocess.run(command, cwd=ROOT, env=env)
                results.append({'seed': seed, 'method': method, 'dtype': dtype, 'gpu': gpu, 'exit_code': result.returncode})
                queues[dtype].task_done()
                if result.returncode:
                    return results
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            receipts = [row for batch in pool.map(worker, slots) for row in batch]
        if any(not queue.empty() for queue in queues.values()):
            receipts.append({'exit_code': 1, 'error': 'Some evaluations remain pending'})
    failed = [row for row in receipts if row['exit_code']]
    print(json.dumps({'phase': args.phase, 'receipts': receipts, 'failed': len(failed)}), flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
