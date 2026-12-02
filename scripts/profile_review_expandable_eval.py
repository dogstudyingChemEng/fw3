"""Engineering-only old Few-NERD H1 validation witness for allocator fragmentation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
from scfc_lora.review_supplement.common import configuration, now, scene_data  # noqa: E402
from scfc_lora.supplement.run import install_candidate  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json, build_model, evaluate, file_hash  # noqa: E402


def main():
    campaign = Path(__file__).resolve().parents[1] / 'artifacts/review_supplement_20261202_v1'
    cfg = configuration(campaign)
    out = campaign / 'engineering_expandable'
    if out.exists():
        raise FileExistsError('Use the registered fresh engineering directory')
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF') != 'expandable_segments:True':
        raise ValueError('Allocator option must be configured before Python/CUDA initialization')
    record = json.loads((campaign / 'execution_amendments/R203G_preflight.json').read_text())
    if record['script_sha256'] != file_hash(Path(__file__)):
        raise ValueError('Engineering script differs from registered preflight')
    started = time.perf_counter()
    torch.cuda.init()
    cap = 12032 * 2**20
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    model = build_model(cfg['model_path'])
    seed_dir = Path(cfg['old_campaign']) / 'fewnerd/seed_13'
    paths = install_candidate(model, seed_dir, 'H1', 'r4')
    scene = scene_data(cfg, 'fewnerd')['H1']
    old = seed_dir / 'H1/r4/val'
    old_config = json.loads((old / 'eval_config.json').read_text())
    files = {str(p.resolve()): file_hash(p) for p in paths}
    if old_config['identity']['files'] != files or len(scene['val']) != 500:
        raise ValueError('Old validation identity differs')
    metrics = evaluate(model, scene['val'], scene['types'], out / 'fewnerd_H1_r4_val',
                       batch_size=cfg['eval_batch'], max_length=cfg['max_length'],
                       max_new_tokens=cfg['max_new_tokens'],
                       identity={'scope': 'engineering_allocator_old_val_only', 'files': files,
                                 'allocator': 'expandable_segments:True', 'cap_bytes': cap})
    rows = [json.loads(s) for s in (out / 'fewnerd_H1_r4_val/predictions.jsonl').read_text().splitlines()]
    old_rows = [json.loads(s) for s in (old / 'predictions.jsonl').read_text().splitlines()]
    if len(rows) != len(old_rows) or len(rows) != 500:
        raise ValueError('Engineering row inventory differs')
    fields = ['example_id', 'text', 'gold_entities', 'generated_token_ids', 'raw_generation', 'parsed_prediction']
    differences = {key: sum(a[key] != b[key] for a, b in zip(rows, old_rows)) for key in fields}
    old_metrics = json.loads((old / 'metrics.json').read_text())
    metric_match = all(metrics[name] == old_metrics[name] for name in ('entity_set', 'span_multiset'))
    segments = torch.cuda.memory_snapshot()
    expandable = any(segment.get('is_expandable') is True for segment in segments)
    result = {'status': 'complete', 'finished_at_utc': now(), 'elapsed_seconds': time.perf_counter() - started,
              'scope': 'engineering-only, old H1 r4 validation; no new test or parameter choice',
              'samples': len(rows), 'cap_bytes': cap, 'allocator_environment': os.environ['PYTORCH_CUDA_ALLOC_CONF'],
              'expandable_segment_observed': expandable, 'gpu': torch.cuda.get_device_name(0),
              'differences': differences, 'dual_raw_metrics_equal': metric_match, 'metrics': metrics,
              'input_sha256': {str(old / name): file_hash(old / name)
                               for name in ('eval_config.json', 'predictions.jsonl', 'metrics.json')},
              'script_sha256': file_hash(Path(__file__)),
              'passed': not any(differences.values()) and metric_match and expandable}
    atomic_json(out / 'summary.json', result)
    print(json.dumps({k: result[k] for k in ('passed', 'differences', 'expandable_segment_observed', 'elapsed_seconds')}))
    return int(not result['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
