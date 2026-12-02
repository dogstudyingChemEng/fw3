"""Resumable supplemental experiment worker; test evaluation is a separate stage."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from .data import load_scene_manifest
from .packages import (dense_delta, export_lora, fit_coefficients, install_basis, install_lora,
                       load_package, make_dictionary_from_lora, reconstruction_diagnostics,
                       save_package)
from .runtime import (atomic_json, audit_metrics, build_model, clear_slots, evaluate, file_hash,
                      precision_settings, stable_seed, train, examples_hash, require_frozen)

ROOT = Path(__file__).resolve().parents[2].parent
DEFAULT_CONFIG = {
    'model_path': '/home/kanghouyu/models/Llama-3.2-1B',
    'alpha': 16.0, 'dropout': 0.05, 'lr': 2e-4, 'train_batch': 8,
    'max_length': 384, 'max_new_tokens': 160, 'eval_batch': 16,
    'crossner_steps': 200, 'fewnerd_steps': 300, 'residual_steps': 150,
    'crossner_seeds': [13, 42, 123], 'fewnerd_seeds': [13, 42, 123, 2026, 3407],
    'data_seed': 20261201, 'b1_mode': 'full', 'allowed_gpus': [0, 1, 2, 3],
    'epsilon': 0.05, 'delta': 0.02, 'source_val_threshold': 0.97,
}


def candidate_paths(seed_dir: Path, scene: str, candidate: str) -> list[Path]:
    if candidate in {'i8', 'i3'}:
        return [seed_dir / scene / candidate / 'deploy.pt']
    if candidate in {'r0', 'r1', 'r2', 'r4'}:
        paths = [seed_dir / 'dictionary.pt', seed_dir / scene / 'coefficients.pt']
        if candidate != 'r0':
            paths.append(seed_dir / scene / candidate / 'deploy.pt')
        return paths
    # Merged packages are stored once and used by every domain.
    return [seed_dir / 'merges' / candidate / 'deploy.pt']


def install_candidate(composed, seed_dir: Path, scene: str, candidate: str) -> list[Path]:
    clear_slots(composed)
    paths = candidate_paths(seed_dir, scene, candidate)
    if candidate in {'r0', 'r1', 'r2', 'r4'}:
        install_basis(composed, 'parent', load_package(paths[0]), load_package(paths[1]))
        if len(paths) == 3:
            install_lora(composed, 'residual', load_package(paths[2]))
    else:
        install_lora(composed, 'adapter', load_package(paths[0]))
    composed.model.eval()
    return paths


def evaluate_candidate(composed, seed_dir, scene, candidate, split, scenes, cfg, *, examples=None, output=None):
    paths = install_candidate(composed, seed_dir, scene, candidate)
    identity = {'scene': scene, 'candidate': candidate, 'split': split,
                'files': {str(p.resolve()): file_hash(p) for p in paths}}
    return evaluate(composed, examples if examples is not None else scenes[scene][split],
                    scenes[scene]['types'], output or seed_dir / scene / candidate / split,
                    batch_size=cfg['eval_batch'], max_length=cfg['max_length'],
                    max_new_tokens=cfg['max_new_tokens'], identity=identity)


def train_candidate(composed, seed_dir, scene, candidate, scenes, cfg, dataset, seed, *, steps=None):
    out = seed_dir / scene / candidate
    rank = int(candidate[1:])
    n_steps = steps if steps is not None else (cfg['residual_steps'] if candidate.startswith('r') else cfg[f'{dataset}_steps'])
    derived_seed = stable_seed(dataset, scene, candidate, seed)
    identity = {'dataset': dataset, 'scene': scene, 'candidate': candidate,
                'examples_sha256': examples_hash(scenes[scene]['train'])}
    if candidate.startswith('r'):
        identity['parent_files'] = {str(p.resolve()): file_hash(p) for p in
                                   [seed_dir / 'dictionary.pt', seed_dir / scene / 'coefficients.pt']}
    training_cfg = {key: cfg[key] for key in ['model_path', 'alpha', 'dropout', 'lr', 'train_batch', 'max_length']}
    identity['prompt_target_sha256'] = file_hash(Path(__file__).parents[1] / 'span_prompt.py')
    expected = dict(training_cfg, rank=rank, steps=n_steps, seed=derived_seed,
                    input_samples=len(scenes[scene]['train']), identity=identity)
    config_path = out / 'train_config.json'
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        if any(previous.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Training cache identity differs: {out}')
    elif (out / 'deploy.pt').exists() or (out / 'train_fp32.pt').exists():
        raise ValueError(f'Model lacks training identity: {out}')
    if (out / 'deploy.pt').exists():
        load_package(out / 'deploy.pt')
        if not (out / 'train_metrics.json').exists():
            raise ValueError(f'Incomplete model record: {out}')
        return
    if (out / 'train_fp32.pt').exists() and (out / 'train_metrics.json').exists():
        raw = load_package(out / 'train_fp32.pt')
        deployed = {**raw, 'metadata': {**raw['metadata'], 'factor_dtype': 'torch.bfloat16'},
                    'modules': {key: {name: (value.to(torch.bfloat16) if isinstance(value, torch.Tensor) else value)
                                      for name, value in values.items()} for key, values in raw['modules'].items()}}
        atomic_json(out / 'deployment.json', save_package(deployed, out / 'deploy.pt'))
        return
    if (out / 'train.jsonl').exists():
        archive = out / f'incomplete_attempt_{time.time_ns()}'
        archive.mkdir()
        for name in ['train.jsonl', 'train_metrics.json', 'train_config.json']:
            if (out / name).exists():
                (out / name).rename(archive / name)
    clear_slots(composed)
    if candidate.startswith('r'):
        install_basis(composed, 'parent', load_package(seed_dir / 'dictionary.pt'),
                      load_package(seed_dir / scene / 'coefficients.pt'))
    train(composed, scenes[scene]['train'], slot='fit_adapter', rank=rank, steps=n_steps,
          seed=derived_seed, config=cfg, output=out, identity=identity)
    if candidate == 'i8':
        save_package(export_lora(composed, 'fit_adapter', factor_dtype=torch.float32), out / 'train_fp32.pt')
    receipt = save_package(export_lora(composed, 'fit_adapter'), out / 'deploy.pt')
    atomic_json(out / 'deployment.json', receipt)
    clear_slots(composed)


def ensure_dictionary(seed_dir: Path, source: str) -> None:
    dictionary_path = seed_dir / 'dictionary.pt'
    coeff_path = seed_dir / source / 'coefficients.pt'
    if dictionary_path.exists() and coeff_path.exists():
        return
    original = load_package(seed_dir / source / 'i8' / 'train_fp32.pt')
    dictionary, coefficients, diagnostic = make_dictionary_from_lora(original, rank=8)
    if not dictionary_path.exists():
        save_package(dictionary, dictionary_path)
    if not coeff_path.exists():
        save_package(coefficients, coeff_path)
    diagnostic['quantized_reconstruction'] = reconstruction_diagnostics(dense_delta(original), dictionary, coefficients)
    atomic_json(seed_dir / 'dictionary_diagnostics.json', diagnostic)


@torch.no_grad()
def source_forward_audit(composed, seed_dir, source, examples, cfg):
    """Compare actual loaded paths on the same input and prefix, never mixed prefixes."""
    prompt = __import__('scfc_lora.span_prompt', fromlist=['build_span_prompt']).build_span_prompt(examples[0].text)
    enc = composed.tokenizer(prompt, add_special_tokens=False, truncation=True,
                            max_length=cfg['max_length'], return_tensors='pt').to(composed.device)
    captures = {}
    logits = {}
    slot_dtypes = {}
    for candidate in ['i8', 'r0']:
        install_candidate(composed, seed_dir, source, candidate)
        outputs = {}
        slot_dtypes[candidate] = {}
        handles = []
        for key, module in composed.modules.items():
            slot = module.slots['adapter' if candidate == 'i8' else 'parent']
            slot_dtypes[candidate][key] = {name: str(value.dtype) for name, value in list(slot.named_parameters()) + list(slot.named_buffers())}
            slot_dtypes[candidate][key]['scale'] = getattr(slot, 'scale', 'absorbed_into_coefficients')
            handles.append(slot.register_forward_hook(lambda mod, args, output, key=key:
                                                     outputs.__setitem__(key, {'input': args[0].detach().cpu(),
                                                                              'output': output.detach().cpu()})))
        try:
            logits[candidate] = composed.model(**enc, logits_to_keep=1).logits[:, -1].float().cpu()
        finally:
            for handle in handles:
                handle.remove()
        captures[candidate] = outputs
    # Replay the exact I8 layer input through each r0 slot; downstream hidden states
    # otherwise diverge and cannot isolate the adapter arithmetic error.
    layer_errors = {}
    for key, module in composed.modules.items():
        x = captures['i8'][key]['input'].to(composed.device)
        left = captures['i8'][key]['output'].float()
        right = module.slots['parent'](x).detach().float().cpu()
        layer_errors[key] = {'input_dtype': str(x.dtype), 'output_dtype': str(captures['i8'][key]['output'].dtype),
                             'max_absolute': float((left - right).abs().max()),
                             'relative_l2': float(torch.linalg.vector_norm(left - right) / torch.linalg.vector_norm(left).clamp(min=1e-30))}
    diff = logits['i8'] - logits['r0']
    vals, ids = logits['i8'].topk(2)
    result = {'precision': precision_settings(), 'example_id': examples[0].example_id,
              'slot_dtypes': slot_dtypes, 'accumulation': 'adapter FP32 arithmetic -> input dtype -> base output addition',
              'same_prefix_logit_max_absolute': float(diff.abs().max()),
              'i8_next_token': int(ids[0, 0]), 'r0_next_token': int(logits['r0'].argmax(-1)[0]),
              'i8_top2_margin': float(vals[0, 0] - vals[0, 1]), 'same_input_adapter_errors': layer_errors,
              'note': 'Prefill diagnostic only; full-dev source recovery is a separate required gate.'}
    atomic_json(seed_dir / 'source_forward_audit.json', result)
    return result


@torch.no_grad()
def source_generation_audit(composed, seed_dir, source, examples, cfg, *, split_dir='val'):
    from scfc_lora.span_prompt import build_span_prompt
    rows = {}
    for candidate in ['i8', 'r0']:
        rows[candidate] = [json.loads(line) for line in
                           (seed_dir / source / candidate / split_dir / 'predictions.jsonl').read_text().splitlines()]
    if len(rows['i8']) != len(rows['r0']):
        raise ValueError('Source prediction counts differ')
    examples_by_id = {ex.example_id: ex for ex in examples}
    differences = []
    batch_size = cfg['eval_batch']
    for index, (left, right) in enumerate(zip(rows['i8'], rows['r0'])):
        if left['example_id'] != right['example_id']:
            raise ValueError('Source prediction identities differ')
        a, b = left['generated_token_ids'], right['generated_token_ids']
        if a == b:
            continue
        prefix = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        record = {'example_id': left['example_id'], 'first_different_token_index': prefix,
                  'i8_token': a[prefix] if prefix < len(a) else None,
                  'r0_token': b[prefix] if prefix < len(b) else None}
        # Preserve the original batch shape/padding while teacher-forcing the common prefix.
        start = index // batch_size * batch_size
        chunk_rows = rows['i8'][start:start + batch_size]
        chunk = [examples_by_id[row['example_id']] for row in chunk_rows]
        tok = composed.tokenizer
        old = tok.padding_side
        tok.padding_side = 'left'
        encoded = tok([build_span_prompt(ex.text) for ex in chunk], add_special_tokens=False,
                      padding=True, truncation=True, max_length=cfg['max_length'],
                      return_tensors='pt').to(composed.device)
        tok.padding_side = old
        if prefix:
            tails = [row['generated_token_ids'][:prefix] + [tok.pad_token_id] *
                     max(0, prefix - len(row['generated_token_ids'])) for row in chunk_rows]
            encoded['input_ids'] = torch.cat([encoded['input_ids'], torch.tensor(tails, device=composed.device)], dim=1)
            encoded['attention_mask'] = torch.cat([encoded['attention_mask'],
                    torch.ones((len(chunk), prefix), dtype=torch.long, device=composed.device)], dim=1)
        per = {}
        for candidate in ['i8', 'r0']:
            install_candidate(composed, seed_dir, source, candidate)
            prepared = composed.model.prepare_inputs_for_generation(**encoded, use_cache=False, logits_to_keep=1)
            logits = composed.model(**prepared).logits[index - start, -1].float().cpu()
            values, ids = logits.topk(2)
            per[candidate] = logits
            record[candidate + '_replay_top1'] = int(ids[0])
            record[candidate + '_replay_top2_margin'] = float(values[0] - values[1])
        record['same_prefix_logit_max_absolute'] = float((per['i8'] - per['r0']).abs().max())
        record['replay_scope'] = 'same full prefix and original batch; prefill replay can differ numerically from cached decoding'
        differences.append(record)
    audit = {'samples': len(rows['i8']), 'different_token_sequences': len(differences),
             'prediction_differences': differences,
             'r0_gate_still_required': True}
    atomic_json(seed_dir / f'source_generation_audit_{split_dir}.json', audit)
    return audit


def sanity(composed, campaign, scenes, cfg):
    out = campaign / 'sanity'
    source = 'ai'
    train_candidate(composed, out, source, 'i8', scenes, cfg, 'crossner', 13, steps=2)
    ensure_dictionary(out, source)
    atomic_json(out / 'metric_audit.json', audit_metrics(scenes[source]['val'], scenes[source]['types']))
    source_forward_audit(composed, out, source, scenes[source]['val'], cfg)
    for candidate in ['i8', 'r0']:
        evaluate_candidate(composed, out, source, candidate, 'val', scenes, cfg,
                           examples=scenes[source]['val'][:16], output=out / source / candidate / 'smoke_val')
    source_generation_audit(composed, out, source, scenes[source]['val'], cfg, split_dir='smoke_val')
    # Train and reload a target residual to exercise the complete representation.
    target = 'literature'
    train_candidate(composed, out, target, 'i8', scenes, cfg, 'crossner', 13, steps=2)
    coeff = fit_coefficients(load_package(out / 'dictionary.pt'),
                             load_package(out / target / 'i8' / 'train_fp32.pt'))
    if not (out / target / 'coefficients.pt').exists():
        save_package(coeff, out / target / 'coefficients.pt')
    train_candidate(composed, out, target, 'r2', scenes, cfg, 'crossner', 13, steps=2)
    evaluate_candidate(composed, out, target, 'r2', 'val', scenes, cfg,
                       examples=scenes[target]['val'][:8], output=out / target / 'r2' / 'smoke_val')
    atomic_json(out / 'completed.json', {'training_inference_smoke': True, 'formal_experiment': False})


def benchmark(composed, campaign, scenes, cfg, *, large=False, family_filter='all'):
    out = campaign / 'sanity'
    # Fixed length-stratified coverage of every official dev domain; no test inputs.
    examples = []
    per_domain = 128 if large else 32
    bench_root = campaign / ('benchmark_large' if large else 'benchmark')
    for scene in sorted(scenes):
        ordered = sorted(scenes[scene]['val'], key=lambda ex: (len(ex.tokens), ex.example_id))
        examples.extend(ordered[round(i * (len(ordered) - 1) / (per_domain - 1))] for i in range(per_domain))
    types = sorted({kind for scene in scenes.values() for kind in scene['types']})
    atomic_json(bench_root / f'samples_{family_filter}.json',
                [{'id': ex.example_id, 'scene': ex.scene_id, 'tokens': len(ex.tokens)} for ex in examples])
    records = {}
    for scene, candidate in [('ai', 'i8'), ('literature', 'r2')]:
        if family_filter != 'all' and candidate != family_filter:
            continue
        paths = install_candidate(composed, out, scene, candidate)
        family = f'{scene}_{candidate}'
        records[family] = {}
        reference = None
        grid = [128, 256, 512] if large else cfg.get('inference_batch_candidates', [16, 32, 64, 128])
        for batch in grid:
            target = bench_root / family / f'batch_{batch}'
            try:
                result = evaluate(composed, examples, types, target, batch_size=batch,
                         max_length=cfg['max_length'], max_new_tokens=cfg['max_new_tokens'],
                         identity={'family': family, 'role': 'throughput_only',
                                   'files': {str(p.resolve()): file_hash(p) for p in paths}})
                rows = [json.loads(line) for line in (target / 'predictions.jsonl').read_text().splitlines()]
                if reference is None:
                    reference = rows
                result['different_token_sequences_vs_reference'] = sum(
                    left['generated_token_ids'] != right['generated_token_ids'] for left, right in zip(reference, rows))
                result['reference_batch'] = grid[0]
                result['sample_count'] = len(examples)
                result['scope'] = 'two-step smoke models; formal candidate-family costs still require M1 calibration'
                records[family][str(batch)] = result
            except torch.cuda.OutOfMemoryError as error:
                records[family][str(batch)] = {'error': 'CUDA_OOM', 'detail': str(error)}
                torch.cuda.empty_cache()
            atomic_json(bench_root / f'throughput_{family_filter}.json', records)


def seed_dev(composed, campaign, scenes, cfg, dataset, seed):
    source = 'ai' if dataset == 'crossner' else 'source'
    out = campaign / dataset / f'seed_{seed}'
    train_candidate(composed, out, source, 'i8', scenes, cfg, dataset, seed)
    ensure_dictionary(out, source)
    source_forward_audit(composed, out, source, scenes[source]['val'], cfg)
    i8 = evaluate_candidate(composed, out, source, 'i8', 'val', scenes, cfg)
    r0 = evaluate_candidate(composed, out, source, 'r0', 'val', scenes, cfg)
    source_generation_audit(composed, out, source, scenes[source]['val'], cfg)
    reference = i8['entity_set']['f1']
    recovery = r0['entity_set']['f1'] / reference if reference > 0 else None
    gate = {'i8_f1': reference, 'r0_f1': r0['entity_set']['f1'], 'recovery': recovery,
            'passed': reference > 0 and recovery >= cfg['source_val_threshold']}
    atomic_json(out / 'source_gate.json', gate)
    if not gate['passed']:
        raise ValueError(f'Source deployment gate failed: {gate}')
    for scene in scenes:
        train_candidate(composed, out, scene, 'i8', scenes, cfg, dataset, seed)
        evaluate_candidate(composed, out, scene, 'i8', 'val', scenes, cfg)
        if scene != source:
            coeff_path = out / scene / 'coefficients.pt'
            if not coeff_path.exists():
                coeff = fit_coefficients(load_package(out / 'dictionary.pt'), load_package(out / scene / 'i8' / 'train_fp32.pt'))
                save_package(coeff, coeff_path)
        for rank in ([2] if scene == source else [1, 2, 4]):
            candidate = f'r{rank}'
            train_candidate(composed, out, scene, candidate, scenes, cfg, dataset, seed)
            evaluate_candidate(composed, out, scene, candidate, 'val', scenes, cfg)
    atomic_json(out / 'core_dev_complete.json', {'seed': seed, 'dataset': dataset, 'source_gate': gate})


def seed_test(composed, campaign, scenes, cfg, dataset, seed):
    freeze_path = campaign / dataset / 'test_freeze.json'
    if not freeze_path.exists():
        raise ValueError('No block-wide test freeze')
    freeze = json.loads(freeze_path.read_text())
    if freeze['protocol'] != cfg or freeze['manifest_sha256'] != file_hash(campaign / 'm0_data' / f'{dataset}_manifest.json'):
        raise ValueError('Test freeze differs from current protocol/data')
    expected = {str(s) for s in cfg[f'{dataset}_seeds']}
    if set(freeze['seeds']) != expected or set(freeze['test_union']) != expected:
        raise ValueError('Test freeze does not contain every expected seed')
    out = campaign / dataset / f'seed_{seed}'
    frozen_packages = freeze['deployment_file_sha256']
    for scene, candidates in freeze['test_union'][str(seed)].items():
        for candidate in candidates:
            for path in candidate_paths(out, scene, candidate):
                if str(path.resolve()) not in frozen_packages or file_hash(path) != frozen_packages[str(path.resolve())]:
                    raise ValueError(f'Test package missing from freeze or changed: {path}')
    for scene, candidates in freeze['test_union'][str(seed)].items():
        for candidate in candidates:
            evaluate_candidate(composed, out, scene, candidate, 'test', scenes, cfg)
    atomic_json(out / 'test_complete.json', {'seed': seed, 'dataset': dataset, 'freeze_sha256': file_hash(freeze_path)})


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--stage', choices=['sanity', 'benchmark', 'benchmark-large', 'seed-dev', 'i3-dev', 'i3-train', 'seed-test'], required=True)
    parser.add_argument('--family', choices=['i8','r2','all'], default='all')
    parser.add_argument('--dataset', choices=['crossner', 'fewnerd'], default='crossner')
    parser.add_argument('--seed', type=int, default=13)
    args = parser.parse_args()
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask not in {'0', '1', '2', '3'}:
        raise ValueError('Set exactly one authorized physical GPU via CUDA_VISIBLE_DEVICES=0/1/2/3')
    campaign = args.campaign.resolve()
    cfg = json.loads((campaign / 'protocol.json').read_text()) if (campaign / 'protocol.json').exists() else DEFAULT_CONFIG
    if args.stage in {'seed-dev', 'i3-dev', 'i3-train', 'seed-test'}:
        require_frozen(campaign)
        if args.seed not in cfg[f'{args.dataset}_seeds']:
            raise ValueError('Seed outside frozen protocol')
        if args.dataset == 'fewnerd':
            gate_path = campaign / 'm3_go.json'
            gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
            if gate.get('run_b4') is not True or set(map(str, gate.get('expected_seeds', []))) != set(map(str, cfg['crossner_seeds'])):
                raise ValueError('B4 requires affirmative M3 go gate for all registered seeds')
    scenes = load_scene_manifest(campaign / 'm0_data' / f'{args.dataset}_manifest.json')
    composed = build_model(cfg['model_path'])
    start = time.perf_counter()
    if args.stage == 'sanity':
        sanity(composed, campaign, scenes, cfg)
    elif args.stage in {'benchmark', 'benchmark-large'}:
        benchmark(composed, campaign, scenes, cfg, large=args.stage == 'benchmark-large', family_filter=args.family)
    elif args.stage in {'i3-dev', 'i3-train'}:
        if args.stage == 'i3-dev' and args.dataset != 'crossner':
            raise ValueError('B4 I3 does not use full dev')
        if args.dataset == 'fewnerd':
            branch = json.loads((campaign / 'i3_branch.json').read_text())
            if branch.get('enabled') is not True:
                raise ValueError('B4 I3 was not enabled before test')
        out = campaign / args.dataset / f'seed_{args.seed}'
        for scene in scenes:
            train_candidate(composed, out, scene, 'i3', scenes, cfg, args.dataset, args.seed)
            if args.stage == 'i3-dev':
                evaluate_candidate(composed, out, scene, 'i3', 'val', scenes, cfg)
        atomic_json(out / ('i3_dev_complete.json' if args.stage == 'i3-dev' else 'i3_train_complete.json'), {'seed': args.seed, 'dataset': args.dataset})
    elif args.stage == 'seed-test':
        seed_test(composed, campaign, scenes, cfg, args.dataset, args.seed)
    else:
        seed_dev(composed, campaign, scenes, cfg, args.dataset, args.seed)
    print(json.dumps({'event': 'stage_complete', 'stage': args.stage, 'elapsed_seconds': time.perf_counter() - start}), flush=True)


if __name__ == '__main__':
    main()
