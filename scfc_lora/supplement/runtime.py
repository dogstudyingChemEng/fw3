"""Training and persisted generation for the supplemental frozen protocol."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scfc_lora.generative import SampleTooLong
from scfc_lora.generative_span import build_span_features
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.span_data import gold_entities
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.span_prompt import build_span_prompt, build_span_target, parse_span_json


REPO_ROOT = Path(__file__).resolve().parents[2]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def examples_hash(examples) -> str:
    payload = [{'id': ex.example_id, 'tokens': list(ex.tokens), 'text': ex.text,
                'entities': gold_entities(ex)} for ex in examples]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def require_frozen(campaign: Path) -> dict:
    path = campaign / 'm0_frozen.json'
    if not path.exists():
        raise ValueError('M0 not frozen')
    frozen = json.loads(path.read_text())
    if frozen.get('ready_for_formal_runs') is not True:
        raise ValueError('M0 not ready for formal runs')
    if frozen.get('protocol_sha256') != file_hash(campaign / 'protocol.json'):
        raise ValueError('Frozen protocol differs from current protocol')
    if not frozen.get('frozen_files'):
        raise ValueError('Frozen data/code/plan records missing')
    for name, expected in frozen['frozen_files'].items():
        source = Path(name) if Path(name).is_absolute() else REPO_ROOT / name
        if not source.exists() or file_hash(source) != expected:
            raise ValueError(f'Frozen file changed: {source}')
    return frozen


def stable_seed(dataset: str, scene: str, candidate: str, seed: int) -> int:
    key = f'{dataset}/{scene}/{candidate}/{seed}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'little') % (2**31)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def precision_settings() -> dict:
    return {'torch_version': str(torch.__version__),
            'cuda_version': torch.version.cuda,
            'matmul_precision': torch.get_float32_matmul_precision(),
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'autocast_enabled': torch.is_autocast_enabled(),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}


def build_model(model_path: str, device: str = 'cuda:0') -> ComposedLM:
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return ComposedLM.from_pretrained(model_path, device=device,
                                     torch_dtype='bfloat16', local_files_only=True)


def clear_slots(composed: ComposedLM) -> None:
    names = set()
    for module in composed.modules.values():
        names.update(module.slots.keys())
    for name in sorted(names):
        composed.remove_slot(name)


def collate(features: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    length = max(len(f['input_ids']) for f in features)
    return {key: torch.tensor([f[key] + [fill] * (length - len(f[key]))
                              for f in features], dtype=torch.long)
            for key, fill in [('input_ids', pad_id), ('attention_mask', 0), ('labels', -100)]}


def make_features(examples, tokenizer, max_length=384):
    features, excluded = [], []
    for ex in examples:
        try:
            features.append(build_span_features(ex, tokenizer, max_length))
        except SampleTooLong:
            excluded.append(ex.example_id)
    if not features:
        raise ValueError('No train examples fit the frozen max_length')
    return features, excluded


def _is_cuda_device(device) -> bool:
    return torch.device(device).type == 'cuda'


def _cuda_memory_policy(device, stage: str) -> dict | None:
    """Operational limits, excluded from numerical cache identity; MiB uses 2**20.

    SCFC_CUDA_{TRAIN,EVAL}_PEAK_MIB overrides SCFC_CUDA_PEAK_MIB (default 0,
    admission disabled). Set this to a measured *total process* reserved peak,
    including the loaded model. SCFC_CUDA_MARGIN_MIB defaults to 1024.
    Admission waits at most SCFC_CUDA_WAIT_SECONDS (300), polling every
    SCFC_CUDA_POLL_SECONDS (5, at most 60). Evaluation retries an OOM with the
    identical batch SCFC_CUDA_OOM_RETRIES times (2, at most 10), sleeping
    SCFC_CUDA_RETRY_SECONDS (5, at most 60) between attempts. Training never
    retries a step because an OOM can leave gradients/optimizer state changed.
    CPU execution ignores all of these settings.
    """
    if not _is_cuda_device(device):
        return None

    def number(name, default, *, maximum=None, positive=False):
        value = float(os.environ.get(name, default))
        if (not math.isfinite(value) or value < 0 or (positive and value == 0)
                or (maximum is not None and value > maximum)):
            raise ValueError(f'Invalid {name}: {value}')
        return value

    fallback = os.environ.get('SCFC_CUDA_PEAK_MIB', '0')
    peak = number(f'SCFC_CUDA_{stage.upper()}_PEAK_MIB', fallback)
    retries = number('SCFC_CUDA_OOM_RETRIES', 2, maximum=10) if stage == 'eval' else 0
    if int(retries) != retries:
        raise ValueError('SCFC_CUDA_OOM_RETRIES must be an integer')
    return {'peak_bytes': int(peak * 2**20),
            'margin_bytes': int(number('SCFC_CUDA_MARGIN_MIB', 1024) * 2**20),
            'wait_seconds': number('SCFC_CUDA_WAIT_SECONDS', 300),
            'poll_seconds': number('SCFC_CUDA_POLL_SECONDS', 5, maximum=60, positive=True),
            'oom_retries': int(retries),
            'retry_seconds': number('SCFC_CUDA_RETRY_SECONDS', 5, maximum=60)
            if stage == 'eval' else 0}


def _cuda_peak_memory(device) -> dict:
    return {'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if _is_cuda_device(device) else 0,
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if _is_cuda_device(device) else 0}


def _wait_for_cuda_memory(device, policy: dict | None, context: dict) -> None:
    """Admission is a bounded observation, not a reservation against other jobs."""
    if policy is None or policy['peak_bytes'] == 0:
        return
    deadline = time.monotonic() + policy['wait_seconds']
    required = policy['peak_bytes'] + policy['margin_bytes']
    while True:
        free, total = torch.cuda.mem_get_info(device)
        own_reserved = torch.cuda.memory_reserved(device)
        available = free + own_reserved
        if required > total:
            raise ValueError(f'CUDA peak plus margin ({required} bytes) exceeds device capacity ({total} bytes)')
        if available >= required:
            return
        remaining = deadline - time.monotonic()
        event = dict(context, event='cuda_memory_wait' if remaining > 0 else 'cuda_memory_timeout',
                     free_bytes=free, own_reserved_bytes=own_reserved,
                     required_bytes=required, remaining_seconds=max(0, remaining))
        print(json.dumps(event), flush=True)
        if remaining <= 0:
            raise TimeoutError(f'CUDA memory admission timed out: {available} < {required} bytes')
        time.sleep(min(policy['poll_seconds'], remaining))


def _empty_cuda_cache(device) -> None:
    # The selected device need not be the process's current CUDA device.
    with torch.cuda.device(device):
        torch.cuda.empty_cache()


def _generate_once(composed, prompts, max_length, max_new_tokens) -> list[list[int]]:
    """Keep GPU temporaries in this frame; return a whole batch on CPU before writing."""
    tok = composed.tokenizer
    encoded = tok(prompts, add_special_tokens=False, padding=True, truncation=True,
                  max_length=max_length, return_tensors='pt').to(composed.device)
    generated = composed.model.generate(**encoded, do_sample=False, max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return generated[:, encoded['input_ids'].shape[1]:].detach().cpu().tolist()


def _generate_with_retry(composed, prompts, max_length, max_new_tokens, policy, context):
    retries = policy['oom_retries'] if policy is not None else 0
    for attempt in range(retries + 1):
        _wait_for_cuda_memory(composed.device, policy, dict(context, attempt=attempt + 1))
        try:
            return _generate_once(composed, prompts, max_length, max_new_tokens)
        except torch.cuda.OutOfMemoryError as error:
            if policy is None:
                raise
            detail = str(error)
        # Leave the except block first so the traceback no longer retains GPU tensors.
        gc.collect()
        _empty_cuda_cache(composed.device)
        event = dict(context, event='cuda_oom_retry' if attempt < retries else 'cuda_oom_exhausted',
                     attempt=attempt + 1, max_attempts=retries + 1, detail=detail)
        print(json.dumps(event), flush=True)
        if attempt == retries:
            raise torch.cuda.OutOfMemoryError(
                f'CUDA OOM after {retries + 1} attempts with unchanged batch size '
                f'{len(prompts)}; {detail}'
            ) from None
        time.sleep(policy['retry_seconds'])


def train(composed, examples, *, slot: str, rank: int, steps: int,
          seed: int, config: dict, output: Path, identity: dict | None = None) -> dict:
    """Train only a new LoRA slot; any installed basis parent stays frozen."""
    output.mkdir(parents=True, exist_ok=True)
    policy = _cuda_memory_policy(composed.device, 'train')
    if policy is not None:
        torch.cuda.reset_peak_memory_stats(composed.device)
    start = time.perf_counter()
    losses = []
    context = {'stage': 'train', 'output': str(output), 'batch_size': config['train_batch']}
    try:
        _wait_for_cuda_memory(composed.device, policy, dict(context, step=0))
        seed_all(seed)
        features, excluded = make_features(examples, composed.tokenizer, config['max_length'])
        composed.add_lora(slot, r=rank, alpha=config['alpha'], dropout=config['dropout'], trainable=True)
        composed.set_gate(slot, 1.0)
        params = composed.parameters_for([slot], trainable_only=True)
        optimizer = torch.optim.AdamW(params, lr=config['lr'])
        composed.model.train()
        atomic_json(output / 'train_config.json', dict(config, rank=rank, steps=steps, seed=seed,
                    input_samples=len(examples), usable_samples=len(features), dropped_ids=excluded, identity=identity or {}))
        with (output / 'train.jsonl').open('w') as log:
            for step in range(steps):
                optimizer.zero_grad(set_to_none=True)
                _wait_for_cuda_memory(composed.device, policy, dict(context, step=step + 1))
                selected = [features[(step * config['train_batch'] + j) % len(features)]
                            for j in range(config['train_batch'])]
                batch = {k: v.to(composed.device) for k, v in collate(selected, composed.tokenizer.pad_token_id).items()}
                loss = composed.model(**batch).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite training loss at step {step}')
                loss.backward()
                optimizer.step()
                value = float(loss.detach().cpu())
                losses.append(value)
                del loss, batch
                log.write(json.dumps({'step': step + 1, 'loss': value}) + '\n')
                if (step + 1) % 25 == 0 or step + 1 == steps:
                    log.flush()
                    print(json.dumps({'event': 'train_progress', 'output': str(output), 'step': step + 1,
                                      'steps': steps, 'loss': value}), flush=True)
    except Exception as error:
        memory = dict(_cuda_peak_memory(composed.device), status='failed', completed_steps=len(losses),
                      error_type=type(error).__name__, error=str(error), cuda_memory_policy=policy,
                      automatic_step_retry=False)
        atomic_json(output / 'train_memory.json', memory)
        print(json.dumps(dict(context, event='train_failed_no_retry', **memory)), flush=True)
        raise
    composed.model.eval()
    memory = dict(_cuda_peak_memory(composed.device), status='completed', completed_steps=len(losses),
                  cuda_memory_policy=policy, automatic_step_retry=False)
    atomic_json(output / 'train_memory.json', memory)
    result = {'steps': steps, 'seed': seed, 'loss_start': losses[0], 'loss_end': losses[-1],
              'elapsed_seconds': time.perf_counter() - start, 'usable_samples': len(features),
              'dropped_samples': len(excluded), 'precision': precision_settings(),
              **_cuda_peak_memory(composed.device), 'cuda_memory_policy': policy}
    atomic_json(output / 'train_metrics.json', result)
    del optimizer
    return result


@torch.no_grad()
def evaluate(composed, examples, schema_types, output: Path, *, batch_size: int,
             max_length=384, max_new_tokens=160, identity: dict | None = None,
             resume=True) -> dict:
    """Persist raw predictions against gold; resume only the exact candidate/split."""
    output.mkdir(parents=True, exist_ok=True)
    config = {'identity': identity or {}, 'batch_size': batch_size,
              'max_length': max_length, 'max_new_tokens': max_new_tokens,
              'example_ids': [ex.example_id for ex in examples],
              'schema_types': list(schema_types), 'precision': precision_settings(),
              'examples_sha256': examples_hash(examples),
              'prompt_parser_sha256': file_hash(REPO_ROOT / 'scfc_lora/span_prompt.py'),
              'metric_sha256': file_hash(REPO_ROOT / 'scfc_lora/span_metrics.py')}
    config_path = output / 'eval_config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f'Refusing incompatible evaluation cache: {output}')
        if (output / 'metrics.json').exists() and resume:
            return json.loads((output / 'metrics.json').read_text())
    else:
        atomic_json(config_path, config)
    predictions = output / 'predictions.jsonl'
    rows = []
    if predictions.exists() and resume:
        # A killed writer can leave an incomplete final line; only complete rows are reusable.
        valid = []
        for line in predictions.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            if row['example_id'] != examples[len(valid)].example_id:
                raise ValueError('Prediction cache sample order differs')
            valid.append(row)
        rows = valid if len(valid) == len(examples) else valid[:len(valid) // batch_size * batch_size]
        predictions.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    elif predictions.exists():
        raise FileExistsError(predictions)
    policy = _cuda_memory_policy(composed.device, 'eval')
    tok = composed.tokenizer
    old_padding = tok.padding_side
    tok.padding_side = 'left'
    composed.model.eval()
    start = time.perf_counter()
    prior_count = len(rows)
    generated_tokens = 0
    try:
        if policy is not None:
            torch.cuda.reset_peak_memory_stats(composed.device)
        with predictions.open('a') as stream:
            for offset in range(len(rows), len(examples), batch_size):
                chunk = examples[offset:offset + batch_size]
                prompts = [build_span_prompt(ex.text) for ex in chunk]
                original_lengths = [len(ids) for ids in tok(prompts, add_special_tokens=False)['input_ids']]
                token_rows = _generate_with_retry(composed, prompts, max_length, max_new_tokens, policy,
                             {'stage': 'eval', 'output': str(output), 'offset': offset,
                              'batch_size': len(chunk)})
                chunk_rows = []
                for j, ex in enumerate(chunk):
                    ids = token_rows[j]
                    end = ids.index(tok.eos_token_id) + 1 if tok.eos_token_id in ids else len(ids)
                    ids = ids[:end]
                    raw = tok.decode(ids, skip_special_tokens=True)
                    try:
                        parsed = parse_span_json(raw)
                        syntax = structure = True
                    except ValueError:
                        parsed, structure = [], False
                        try:
                            json.loads(raw.strip())
                            syntax = True
                        except json.JSONDecodeError:
                            syntax = False
                    row = {'example_id': ex.example_id, 'scene_id': ex.scene_id, 'gold_entities': gold_entities(ex),
                           'parsed_prediction': parsed, 'raw_generation': raw, 'generated_token_ids': ids,
                           'generated_tokens': len(ids), 'hit_max_new_tokens': len(ids) >= max_new_tokens,
                           'prompt_truncated': original_lengths[j] > max_length,
                           'token_count': len(ex.tokens), 'text': ex.text,
                           'json_syntax_valid': syntax, 'json_structure_valid': structure}
                    chunk_rows.append(row)
                stream.write(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in chunk_rows))
                rows.extend(chunk_rows)
                generated_tokens += sum(row['generated_tokens'] for row in chunk_rows)
                stream.flush()
                if (offset // batch_size) % 10 == 0:
                    print(json.dumps({'event': 'eval_progress', 'output': str(output),
                                      'done': len(rows), 'total': len(examples)}), flush=True)
    finally:
        tok.padding_side = old_padding
    elapsed = time.perf_counter() - start
    metrics = compute_span_metrics(rows, schema_types)
    metrics.update({'last_segment_seconds': elapsed, 'last_segment_samples': len(rows) - prior_count,
                    'last_segment_samples_per_second': (len(rows) - prior_count) / elapsed,
                    'last_segment_generated_tokens': generated_tokens,
                    'prompt_truncated_count': sum(row['prompt_truncated'] for row in rows),
                    **_cuda_peak_memory(composed.device), 'cuda_memory_policy': policy})
    atomic_json(output / 'metrics.json', metrics)
    return metrics


def audit_metrics(examples, schema_types) -> dict:
    rows = []
    for ex in examples[:10]:
        rows.append({'gold_entities': gold_entities(ex), 'parsed_prediction': parse_span_json(build_span_target(ex)),
                     'token_count': len(ex.tokens), 'text': ex.text,
                     'json_syntax_valid': True, 'json_structure_valid': True})
    perfect = compute_span_metrics(rows, schema_types)
    if perfect['entity_set']['f1'] != 1.0 or perfect['span_multiset']['f1'] != 1.0:
        raise AssertionError('Gold target/parser roundtrip failed')
    example = next(ex for ex in examples if ex.entities and len(ex.tokens) > 2)
    altered = parse_span_json(build_span_target(example))
    for item in altered:
        item['start_token'] = len(example.tokens) + 1
        item['end_token'] = len(example.tokens) + 2
    invalid = compute_span_metrics([{'gold_entities': gold_entities(example), 'parsed_prediction': altered,
                                    'token_count': len(example.tokens), 'text': example.text}], schema_types)
    if invalid['entity_set']['f1'] != 1 or invalid['span_multiset']['f1'] != 0:
        raise AssertionError('Entity-set/span distinction failed')
    return {'gold_roundtrip': perfect, 'intentional_wrong_indices': invalid,
            'metric_version': 'existing-span_metrics-v1',
            'metric_source_sha256': file_hash(Path(__file__).parents[1] / 'span_metrics.py')}
