"""Fetch untouched pinned author code and register the official-code diagnostic."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scfc_lora.official_dare.bridge import load_official  # noqa: E402
from scfc_lora.review_supplement.common import now, read, write_once  # noqa: E402
from scfc_lora.supplement.runtime import file_hash, require_frozen  # noqa: E402

COMMIT = '6d49ad96fd69c92013654b837041b868aa806564'


def prepare(campaign: Path):
    upstream = campaign / 'upstream/MergeLM'
    if not upstream.exists():
        upstream.parent.mkdir(parents=True, exist_ok=True)
        cached = Path('/tmp/fw3-official-MergeLM-20261203')
        source = str(cached) if cached.exists() else 'https://github.com/yule-BUAA/MergeLM.git'
        subprocess.run(['git', 'clone', '--no-hardlinks', source, str(upstream)], check=True)
        subprocess.run(['git', '-C', str(upstream), 'checkout', '--detach', COMMIT], check=True)
    source_identity = load_official(upstream, COMMIT)
    write_once(campaign / 'official_source.json', source_identity)
    old = ROOT / 'artifacts/supplement_20261201_v1'
    previous = ROOT / 'artifacts/followup_20261203_v1'
    review = ROOT / 'artifacts/review_supplement_20261202_v1'
    for source in (old, review, previous):
        require_frozen(source)
    manifest = read(old / 'm0_data/crossner_manifest.json')
    scenes = sorted(manifest['scenes'])
    seeds = [13, 42, 123]
    choices = {13: [0.0, 0.01, 0.05, 0.1, 0.5],
               42: [0.0, 0.01, 0.05, 0.1, 0.3],
               123: [0.0, 0.01, 0.05, 0.1, 0.3]}
    candidates = {str(s): [{'name': 'p' + format(p, '.12g').replace('.', 'p'),
                           'drop_rate': p, 'lambda_mean': 1.0, 'official_scaling': 0.2}
                          for p in values] for s, values in choices.items()}
    paths = [old / 'protocol.json', old / 'm0_frozen.json', old / 'm0_data/crossner_manifest.json',
             review / 'dare/test_freeze.json', previous / 'protocol.json',
             previous / 'environment_spec.json', previous / 'preflight/environment_doc_validation.json']
    paths += [old / 'crossner' / f'seed_{s}' / scene / 'i8/train_fp32.pt'
              for s in seeds for scene in scenes]
    paths += [previous / 'dense_diagnostics' / f'seed_{s}' / 'dev_results.json' for s in seeds]
    inputs = {str(p.resolve()): file_hash(p) for p in paths}
    # Carry model/tokenizer and transitive runtime identities into every worker check.
    inputs.update(require_frozen(old)['frozen_files'])
    write_once(campaign / 'inputs.json', inputs)
    config = {'experiment_id': campaign.name, 'seeds': seeds, 'crossner_seeds': seeds,
              'scene_order': scenes, 'candidates': candidates,
              'upstream_commit': COMMIT, 'upstream_path': str(upstream.resolve()),
              'old_campaign': str(old), 'followup_campaign': str(previous),
              'model_path': '/home/kanghouyu/models/Llama-3.2-1B',
              'mask_seed': 0, 'merge_device': 'cpu', 'merge_dtype': 'float32',
              'eval_batch': 256, 'max_length': 384, 'max_new_tokens': 160,
              'expected_dev_rows': 31815, 'expected_evaluation_units': 75,
              'expected_candidates': 15, 'training_steps': 0,
              'worker_peak_mib': 12800, 'worker_margin_mib': 1024,
              'allowed_gpus': [0, 1, 2, 3],
              'resource_policy': 'busy cards and concurrent jobs allowed if memory fits; preserve external processes',
              'statistical_status': 'postreview_full_dev_diagnostic; no_test_evaluation_or_new_selection',
              'representation': 'zero_reference_full_32_parameter_carriers; FP32 CPU effective LoRA deltas',
              'forward': 'untruncated FP32 additive dense update on BF16 base; no base fusion',
              'randomness': 'author native CPU Bernoulli; seed0 reset per candidate; source then sorted module order',
              'selection': 'fixed common small-p grid plus union of historical r16/r18 selected p; lambda_mean1 fixed',
              'created_at_utc': now()}
    draft = campaign / 'protocol_draft.json'
    if draft.exists():
        config['created_at_utc'] = read(draft)['created_at_utc']
    write_once(draft, config)
    spec = read(previous / 'environment_spec.json')
    write_once(campaign / 'environment_spec.json', spec)
    canonical = __import__('hashlib').sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    write_once(campaign / 'environment_reuse.json', {
        'status': 'warm_reuse', 'canonical_spec_sha256': canonical,
        'source': str(previous / 'environment_spec.json'),
        'source_sha256': file_hash(previous / 'environment_spec.json'),
        'witness': str(previous / 'preflight/environment_doc_validation.json'),
        'witness_sha256': file_hash(previous / 'preflight/environment_doc_validation.json'),
        'changed_dependencies': [], 'note': 'Reuse documented current interpreter; no package installation or changed environment document'})
    plan = campaign / 'EXPERIMENT_PLAN.md'
    if not plan.exists():
        shutil.copyfile(ROOT / 'docs/OFFICIAL_DARE.md', plan)
    return config


def check(campaign: Path):
    cfg = read(campaign / 'protocol_draft.json')
    env = dict(os.environ, OFFICIAL_DARE_SOURCE=cfg['upstream_path'],
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    command = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
               'tests/test_official_dare_bridge.py', 'tests/test_official_dare_reporting.py']
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    paths = list((ROOT / 'scfc_lora/official_dare').glob('*.py'))
    paths += [ROOT / 'tests/test_official_dare_bridge.py', ROOT / 'tests/test_official_dare_reporting.py',
              ROOT / 'scripts/report_official_dare.py']
    status = 'passed' if result.returncode == 0 and 'skipped' not in result.stdout else 'failed'
    record = {'status': status, 'exit_code': result.returncode, 'command': command,
              'stdout': result.stdout, 'stderr': result.stderr,
              'tested_files': {str(p.resolve()): file_hash(p) for p in paths}}
    write_once(campaign / 'preflight/tests.json', record)
    print(result.stdout)
    if status != 'passed':
        raise RuntimeError('Official-code tests failed or skipped')
    return record


def freeze(campaign: Path):
    config = read(campaign / 'protocol_draft.json')
    source_identity = load_official(Path(config['upstream_path']), COMMIT)
    if source_identity != read(campaign / 'official_source.json'):
        raise ValueError('Official source identity changed')
    tested = read(campaign / 'preflight/tests.json')
    if tested['exit_code'] != 0 or tested['status'] != 'passed':
        raise ValueError('Official bridge tests did not pass')
    for name, digest in tested['tested_files'].items():
        if file_hash(Path(name)) != digest:
            raise ValueError('Tested source changed')
    inputs = read(campaign / 'inputs.json')
    for name, digest in inputs.items():
        if file_hash(Path(name)) != digest:
            raise ValueError('Registered input changed')
    files = list((ROOT / 'scfc_lora/official_dare').glob('*.py'))
    files += list((ROOT / 'scfc_lora/supplement').glob('*.py'))
    files += [ROOT / 'scfc_lora/review_followup/dense.py', ROOT / 'scfc_lora/review_followup/common.py',
              ROOT / 'scfc_lora/review_supplement/common.py', ROOT / 'scfc_lora/lora_composition.py',
              ROOT / 'scfc_lora/span_metrics.py', ROOT / 'scfc_lora/span_prompt.py',
              ROOT / 'scfc_lora/span_data.py', ROOT / 'scfc_lora/generative_span.py',
              ROOT / 'scripts/run_supplement_job.py', Path(__file__),
              ROOT / 'scripts/dispatch_official_dare.py',
              campaign / 'official_source.json', campaign / 'inputs.json',
              campaign / 'environment_spec.json', campaign / 'environment_reuse.json',
              campaign / 'EXPERIMENT_PLAN.md', campaign / 'preflight/tests.json']
    files += list((Path(config['upstream_path']) / 'model_merging_methods').glob('*.py'))
    files += list((Path(config['upstream_path']) / 'utils').glob('*.py'))
    write_once(campaign / 'protocol.json', config)
    write_once(campaign / 'm0_frozen.json', {
        'ready_for_formal_runs': True, 'frozen_at_utc': now(),
        'protocol_sha256': file_hash(campaign / 'protocol.json'),
        'frozen_files': {**inputs, **{str(p.resolve()): file_hash(p) for p in files}},
        'scope': 'official code CrossNER dev diagnostic; no test selection or previous result overwrite'})
    require_frozen(campaign)
    return {'status': 'frozen'}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, default=ROOT / 'artifacts/official_dare_20261203_v1')
    parser.add_argument('--stage', choices=['prepare', 'check', 'freeze'], required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if campaign.parent != ROOT / 'artifacts':
        raise ValueError('Use a fresh campaign directly under artifacts')
    result = {'prepare': prepare, 'check': check, 'freeze': freeze}[args.stage](campaign)
    print(json.dumps({'status': result.get('status', 'prepared'), 'campaign': str(campaign)}))


if __name__ == '__main__':
    main()
