"""Explicit, recorded recovery of the three pre-SVD initialization failures."""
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
from scripts.dispatch_review_supplement import build_jobs, choose_gpu  # noqa: E402


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', required=True, type=Path)
    args=parser.parse_args()
    root=args.campaign.resolve()
    cfg=configuration(root)
    jobs=[j for j in build_jobs(root,cfg) if j['name'].startswith('dare_')]
    expected=read(root/'execution_amendments/R203A.json')
    from scfc_lora.supplement.runtime import file_hash
    for name, sha in expected['new_file_sha256'].items():
        if file_hash(Path(name))!=sha:
            raise ValueError('Recovery launcher/dispatcher changed after amendment')
    directory=root/'dispatch/dare_recovery'
    directory.mkdir(exist_ok=True)
    with (directory/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        states={j['name']:{'status':'pending'} for j in jobs}
        running={}
        while True:
            for name,(process,log) in list(running.items()):
                code=process.poll()
                if code is not None:
                    log.close()
                    del running[name]
                    job=next(j for j in jobs if j['name']==name)
                    states[name].update(status='completed' if code==0 and Path(job['marker']).exists() else 'failed',
                                        exit_code=code,finished_at_utc=now())
            for job in jobs:
                name=job['name']
                if states[name]['status']!='pending':
                    continue
                if any(states[d]['status'] in ('failed','blocked_dependency') for d in job['dependencies']):
                    states[name]={'status':'blocked_dependency'}
                    continue
                if not all(states[d]['status']=='completed' for d in job['dependencies']):
                    continue
                if Path(job['marker']).exists():
                    states[name]={'status':'completed','prior_marker':job['marker']}
                    continue
                gpu=choose_gpu(root,job,cfg) if job['stage'] else None
                if job['stage'] and gpu is None:
                    continue
                command=job['argv']
                if job['stage']=='dare-build':
                    # Same frozen worker, preceded only by explicit CUDA initialization.
                    command=[sys.executable,'-u','scripts/run_review_dare_initialized.py']+command[4:]
                if job['stage']:
                    attempt=name+('_attempt2' if job['stage']=='dare-build' else '_attempt1')
                    receipt=root/'jobs'/attempt/'receipt.json'
                    if receipt.exists():
                        raise RuntimeError(f'Inspect existing recovery receipt before relaunch: {receipt}')
                    command=[sys.executable,'scripts/run_supplement_job.py','--campaign',str(root),'--name',attempt,
                             '--gpu',str(gpu),'--peak-mib',str(job['peak_mib']),'--margin-mib',str(cfg['worker_margin_mib']),'--']+command
                log=(directory/(name+'.log')).open('a')
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4'))
                running[name]=(process,log)
                states[name]={'status':'running','pid':process.pid,'gpu':gpu,'started_at_utc':now()}
                if job['stage']:
                    deadline=time.monotonic()+10
                    while not receipt.exists() and process.poll() is None and time.monotonic()<deadline:
                        time.sleep(.1)
            atomic_json(directory/'state.json',{'updated_at_utc':now(),'pid':os.getpid(),'jobs':states})
            if not running and not any(v['status']=='pending' for v in states.values()):
                break
            time.sleep(5)
        failures=[k for k,v in states.items() if v['status']!='completed']
        atomic_json(directory/'completion.json',{'status':'failed' if failures else 'complete','failed_jobs':failures,'finished_at_utc':now()})
        return int(bool(failures))


if __name__=='__main__':
    raise SystemExit(main())
