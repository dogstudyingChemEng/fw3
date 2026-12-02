"""Admission reservations and real child exit receipts, without CUDA."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_supplement_job.py'
spec = importlib.util.spec_from_file_location('supplement_job', SCRIPT)
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


def test_reservation_counts_only_unmaterialized_own_peak():
    pid = os.getpid()
    rows = [{'status': 'running', 'gpu': 3, 'peak_mib': 15000, 'child_pid': pid},
            {'status': 'completed', 'gpu': 3, 'peak_mib': 15000, 'child_pid': pid},
            {'status': 'running', 'gpu': 1, 'peak_mib': 15000, 'child_pid': pid}]
    assert job.outstanding_reservation(rows, {pid: 5000}, 3) == 10000
    assert job.outstanding_reservation(rows, {pid: 16000}, 3) == 0


def test_real_exit_receipt_and_duplicate_refusal(tmp_path):
    fake = tmp_path / 'nvidia-smi'
    fake.write_text('#!/bin/sh\ncase "$*" in *query-gpu=memory.free*) echo 65536;; esac\n')
    fake.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ['PATH'])
    command = [sys.executable, str(SCRIPT), '--campaign', str(tmp_path / 'campaign'),
               '--name', 'cpu-receipt', '--gpu', '3', '--', sys.executable,
               '-c', 'print("child ran"); raise SystemExit(7)']
    first = subprocess.run(command, env=env, capture_output=True, text=True)
    assert first.returncode == 7
    directory = tmp_path / 'campaign/jobs/cpu-receipt'
    receipt = json.loads((directory / 'receipt.json').read_text())
    assert receipt['exit_code'] == 7 and receipt['status'] == 'failed'
    assert receipt['gpu'] == 3 and receipt['initial_free_mib'] == 65536
    assert 'child ran' in (directory / 'worker.log').read_text()
    prior = (directory / 'receipt.json').read_bytes()
    second = subprocess.run(command, env=env, capture_output=True, text=True)
    assert second.returncode != 0
    assert (directory / 'receipt.json').read_bytes() == prior
