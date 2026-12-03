"""Register and freeze the unmodified-author, full-HF-model CrossNER run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scfc_lora.official_dare.bridge import load_official, OFFICIAL_COMMIT  # noqa: E402
from scfc_lora.review_supplement.common import now, read, write_once  # noqa: E402
from scfc_lora.supplement.runtime import file_hash, require_frozen  # noqa: E402


def prepare(c):
    old = ROOT / 'artifacts/supplement_20261201_v1'
    prior = ROOT / 'artifacts/official_dare_20261203_v1'
    frozen = require_frozen(old)
    upstream = prior / 'upstream/MergeLM'
    write_once(c / 'official_source.json', load_official(upstream, OFFICIAL_COMMIT))
    manifest = read(old / 'm0_data/crossner_manifest.json')
    scenes = sorted(manifest['scenes'])
    config = {'experiment_id': c.name, 'seeds': [13, 42, 123], 'scene_order': scenes,
              'old_campaign': str(old), 'prior_campaign': str(prior),
              'upstream_path': str(upstream), 'upstream_commit': OFFICIAL_COMMIT,
              'model_path': '/home/kanghouyu/models/Llama-3.2-1B', 'mask_seed': 0,
              'methods': [{'name': 'i8_full', 'kind': 'single', 'p': 0.0},
                          {'name': 'single_dare_p0p9', 'kind': 'single', 'p': 0.9},
                          {'name': 'merge_p0', 'kind': 'merge', 'p': 0.0},
                          {'name': 'merge_p0p1', 'kind': 'merge', 'p': 0.1},
                          {'name': 'merge_p0p2', 'kind': 'merge', 'p': 0.2}],
              'dtypes': ['bfloat16', 'float32'], 'eval_batch': 256,
              'max_length': 384, 'max_new_tokens': 160,
              'expected_rows': 63630, 'expected_units': 150, 'expected_overlays': 39,
              'expected_groups': 30, 'new_training_steps': 0,
              'weight_format': 'delta_weight', 'mask_strategy': 'random', 'use_weight_rescale': True,
              'mask_apply_method': 'average_merging', 'exclude_param_names_regex': [],
              'merge_dtype': 'float32', 'merge_device': 'cpu', 'input_representation': 'actual_full_HF_models',
              'parameter_order': 'native HF named_parameters; no omissions or custom sorting',
              'output_representation': 'lossless absolute weight overlay restored into ordinary full HF model',
              'allowed_gpus': [0, 1, 2, 3], 'peak_mib': {'bfloat16': 12032, 'float32': 22528},
              'margin_mib': 1024, 'cpu_threads': 4,
              'selection_policy': 'fixed author-example/default rates; no outcome-driven selection',
              'statistical_status': 'postreview_development_diagnostic_not_new_holdout',
              'created_at_utc': now()}
    draft = c / 'protocol_draft.json'
    if draft.exists():
        config['created_at_utc'] = read(draft)['created_at_utc']
    write_once(draft, config)
    inputs = dict(frozen['frozen_files'])
    inputs.update({str(old / 'protocol.json'): file_hash(old / 'protocol.json'),
                   str(old / 'm0_frozen.json'): file_hash(old / 'm0_frozen.json')})
    for seed in config['seeds']:
        for scene in scenes:
            p = old / 'crossner' / f'seed_{seed}' / scene / 'i8/train_fp32.pt'
            inputs[str(p)] = file_hash(p)
    write_once(c / 'inputs.json', inputs)
    write_once(c / 'environment_spec.json', read(prior / 'environment_spec.json'))
    write_once(c / 'environment_reuse.json', read(prior / 'environment_reuse.json'))
    if not (c / 'EXPERIMENT_PLAN.md').exists():
        shutil.copyfile(ROOT / 'docs/AUTHOR_FULL_MODEL_DARE.md', c / 'EXPERIMENT_PLAN.md')
    return {'status': 'prepared'}


def check(c):
    config = read(c / 'protocol_draft.json')
    command = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
               'tests/test_author_full_model_core.py', 'tests/test_author_full_model_reporting.py']
    env = dict(os.environ, OFFICIAL_DARE_SOURCE=config['upstream_path'],
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    files = list((ROOT / 'scfc_lora/author_full_model').glob('*.py'))
    files += [ROOT / 'scripts/report_author_full_model.py', ROOT / 'tests/test_author_full_model_core.py',
              ROOT / 'tests/test_author_full_model_reporting.py']
    status = 'passed' if result.returncode == 0 and 'skipped' not in result.stdout else 'failed'
    record = {'status': status, 'exit_code': result.returncode, 'command': command,
              'stdout': result.stdout, 'stderr': result.stderr,
              'tested_files': {str(p): file_hash(p) for p in files}}
    write_once(c / 'preflight/tests.json', record)
    print(result.stdout)
    if status != 'passed':
        raise RuntimeError('Full-model regression checks failed/skipped')
    return record


def freeze(c):
    cfg = read(c / 'protocol_draft.json')
    if read(c / 'preflight/tests.json')['status'] != 'passed' or read(c / 'preflight/gpu_smoke.json')['status'] != 'complete':
        raise ValueError('Preflight not complete')
    source = load_official(Path(cfg['upstream_path']), OFFICIAL_COMMIT)
    if source != read(c / 'official_source.json'):
        raise ValueError('Author source changed')
    for name, digest in read(c / 'preflight/tests.json')['tested_files'].items():
        if file_hash(Path(name)) != digest:
            raise ValueError('Tested code changed')
    paths = list((ROOT / 'scfc_lora/author_full_model').glob('*.py'))
    paths += [ROOT / 'scfc_lora/official_dare/bridge.py', Path(__file__),
              ROOT / 'scripts/dispatch_author_full_model.py',
              ROOT / 'scripts/report_author_full_model.py',
              c / 'EXPERIMENT_PLAN.md', c / 'official_source.json', c / 'inputs.json',
              c / 'environment_spec.json', c / 'environment_reuse.json',
              c / 'preflight/tests.json', c / 'preflight/gpu_smoke.json']
    paths += [Path(cfg['upstream_path']) / rel for rel in source['file_sha256']]
    frozen_files = {**read(c / 'inputs.json'), **{str(p.resolve()): file_hash(p) for p in paths}}
    for name, digest in frozen_files.items():
        if file_hash(Path(name)) != digest:
            raise ValueError('Input changed before freeze')
    write_once(c / 'protocol.json', cfg)
    write_once(c / 'm0_frozen.json', {'ready_for_formal_runs': True,
               'frozen_at_utc': now(), 'protocol_sha256': file_hash(c / 'protocol.json'),
               'frozen_files': frozen_files, 'scope': 'full-model author DARE on CrossNER dev, two precision controls'})
    require_frozen(c)
    return {'status': 'frozen'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, default=ROOT / 'artifacts/author_full_model_20261203_v1')
    parser.add_argument('--stage', choices=['prepare', 'check', 'freeze'], required=True)
    args = parser.parse_args()
    c = args.campaign.resolve()
    if c.parent != ROOT / 'artifacts':
        raise ValueError('Use a new artifacts campaign')
    print(json.dumps({'prepare': prepare, 'check': check, 'freeze': freeze}[args.stage](c)))
