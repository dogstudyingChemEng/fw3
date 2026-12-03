"""Memory-admitted parallel development evaluation of all registered candidates."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
    parser.add_argument('--gpu-slots', default='0,1,2,3,3,3')
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    require_frozen(campaign)
    config = json.loads((campaign / 'protocol.json').read_text())
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    if args.phase == 'build':
        def build(seed):
            directory = campaign / 'build_jobs' / f'seed_{seed}'
            directory.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, '-u', '-m', 'scfc_lora.official_dare.worker',
                       '--campaign', str(campaign), '--stage', 'build', '--seed', str(seed)]
            with (directory / 'worker.log').open('x') as stream:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            receipt = {'seed': seed, 'exit_code': result.returncode, 'argv': command}
            atomic_json(directory / 'receipt.json', receipt)
            return receipt
        with ThreadPoolExecutor(max_workers=3) as pool:
            receipts = list(pool.map(build, config['seeds']))
    else:
        tasks = Queue()
        # Mix training seeds within each p tier, so the common diagnostic completes first.
        for index in range(5):
            for seed in config['seeds']:
                name = config['candidates'][str(seed)][index]['name']
                if not (campaign / f'seed_{seed}' / 'candidates' / name / 'dev_complete.json').exists():
                    tasks.put((seed, name))
        def worker(gpu):
            results = []
            while True:
                try:
                    seed, name = tasks.get_nowait()
                except Empty:
                    return results
                prefix = f'dev_{seed}_{name}_attempt'
                attempt = 1
                while (campaign / 'jobs' / f'{prefix}{attempt}').exists():
                    attempt += 1
                command = [sys.executable, str(ROOT / 'scripts/run_supplement_job.py'),
                           '--campaign', str(campaign), '--name', f'{prefix}{attempt}',
                           '--gpu', str(gpu), '--peak-mib', str(config['worker_peak_mib']),
                           '--margin-mib', str(config['worker_margin_mib']), '--',
                           sys.executable, '-u', '-m', 'scfc_lora.official_dare.worker',
                           '--campaign', str(campaign), '--stage', 'dev', '--seed', str(seed), '--candidate', name]
                result = subprocess.run(command, cwd=ROOT, env=env)
                results.append({'seed': seed, 'candidate': name, 'gpu': gpu, 'exit_code': result.returncode})
                tasks.task_done()
                if result.returncode != 0:
                    # Preserve failed output; root inspects before any numerical retry.
                    return results
        slots = [int(x) for x in args.gpu_slots.split(',')]
        if not slots or any(x not in config['allowed_gpus'] for x in slots):
            raise ValueError('Unregistered GPU slot')
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            receipts = [r for batch in pool.map(worker, slots) for r in batch]
    failed = [r for r in receipts if r['exit_code'] != 0]
    print(json.dumps({'phase': args.phase, 'receipts': receipts, 'failed': len(failed)}), flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
