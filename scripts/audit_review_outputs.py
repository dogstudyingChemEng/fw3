"""Read-only integrity checks for the post-review campaign; never load a model.

Checks available completed units while runs are active. --require-complete also
requires all final B1/B2/B3 reports/routes and returns nonzero for pending work.
Only an explicitly requested --output audit receipt may be written. This is a
deterministic consistency audit, not an independent semantic/scientific review.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scfc_lora.span_prompt import parse_span_json  # noqa: E402
from scfc_lora.span_metrics import compute_span_metrics  # noqa: E402
from scfc_lora.supplement.data import load_scene_manifest  # noqa: E402
from scfc_lora.supplement.packages import load_package, payload_bytes  # noqa: E402
from scfc_lora.supplement.runtime import examples_hash, stable_seed  # noqa: E402
from scfc_lora.review_supplement.dare import default_dare_configs, dare_config_id  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


SCRIPT_SHA256 = digest(__file__)


def reparse(raw):
    """Match the frozen runtime's error handling, including [] on parse failure."""
    try:
        parsed = parse_span_json(raw)
        return parsed, True, True
    except ValueError:
        try:
            json.loads(raw.strip())
            syntax = True
        except json.JSONDecodeError:
            syntax = False
        return [], syntax, False


def gold_signature(items):
    return sorted((x['text'], x['type'], x['start_token'], x['end_token']) for x in items)


class Audit:
    def __init__(self, campaign):
        self.root = Path(campaign).resolve()
        self.hashes, self.packages, self.units = {}, {}, {}
        self.pending, self.errors, self.counts = set(), [], Counter()
        self.cfg = self.read(self.root / 'protocol.json')
        self.old = Path(self.cfg['old_campaign']).resolve()
        self.data = {d: load_scene_manifest(self.old / f'm0_data/{d}_manifest.json')
                     for d in ('crossner', 'fewnerd')}
        self.old_freeze = {d: self.read(self.old / d / 'test_freeze.json') for d in self.data}
        self.protocol_hash = self.hash(self.root / 'protocol.json')
        self.expected_new_tests = set()
        self.started_at = datetime.now(timezone.utc).isoformat()

    def hash(self, path):
        path = Path(path).resolve()
        if str(path) not in self.hashes:
            self.hashes[str(path)] = digest(path)
        return self.hashes[str(path)]

    def read(self, path):
        path = Path(path)
        value = json.loads(path.read_text())
        self.hash(path)
        return value

    def maybe(self, path):
        if not Path(path).is_file():
            self.pending.add(str(Path(path).resolve()))
            return None
        return self.read(path)

    def check(self, label, function, *args):
        try:
            return function(*args)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
            self.errors.append({'check': str(label), 'type': type(error).__name__, 'message': str(error)})
            return None

    def bound_hashes(self, mapping):
        for path, expected in mapping.items():
            require(self.hash(path) == expected, f'Hash mismatch: {path}')

    def package(self, path):
        path = Path(path).resolve()
        if path not in self.packages:
            package = load_package(path)
            self.packages[path] = {'payload': payload_bytes(package), 'file': path.stat().st_size,
                                   'sha256': self.hash(path)}
        return self.packages[path]

    def marker(self, path, dataset=None, seed=None, rank=None):
        record = self.maybe(path)
        if record is None:
            return None
        require(record['status'] == 'complete', f'Incomplete marker: {path}')
        identity = record['identity']
        expected = {'protocol_sha256': self.protocol_hash}
        expected.update({k: v for k, v in [('dataset', dataset), ('seed', seed), ('rank', rank)] if v is not None})
        require(all(identity.get(k) == v for k, v in expected.items()), f'Marker identity mismatch: {path}')
        return record

    def aggregate(self, record, scenes, label):
        require(set(record['per_scene']) == set(scenes), f'Aggregate scenes differ: {label}')
        for metric, macro in [('entity_set', 'macro_entity_f1'), ('span_multiset', 'macro_span_f1')]:
            require(all(record['per_scene'][s][metric] == values[metric] for s, values in scenes.items()),
                    f'Aggregate raw counts differ: {label}/{metric}')
            require(record[macro] == mean(values[metric]['f1'] for values in scenes.values()),
                    f'Aggregate macro differs: {label}/{metric}')

    def old_paths(self, dataset, seed, scene, candidate):
        base = self.old / dataset / f'seed_{seed}'
        if candidate in ('i8', 'i3'):
            return [base / scene / candidate / 'deploy.pt']
        if candidate in ('r0', 'r1', 'r2', 'r4'):
            paths = [base / 'dictionary.pt', base / scene / 'coefficients.pt']
            return paths if candidate == 'r0' else paths + [base / scene / candidate / 'deploy.pt']
        return [base / 'merges' / candidate / 'deploy.pt']

    def route(self, path, file_root, choices, files):
        route = self.maybe(path)
        if route is None:
            return None
        require(route['version'] == 1 and route['choices'] == choices, f'Routing choices mismatch: {path}')
        actual = {(Path(file_root) / p).resolve() for p in route['files']}
        expected = {Path(p).resolve() for p in files}
        require(actual == expected and len(actual) == len(route['files']), f'Routing file set mismatch: {path}')
        sizes = [self.package(p) for p in sorted(actual)]
        return {'payload_bytes': sum(x['payload'] for x in sizes),
                'package_bytes': sum(x['file'] for x in sizes) + Path(path).stat().st_size,
                'routing_manifest_bytes': Path(path).stat().st_size}

    def unit(self, path, dataset, seed, scene, candidate, split, files, new=False):
        path = Path(path).resolve()
        if path in self.units:
            return self.units[path]
        if new and split == 'test':
            self.expected_new_tests.add(path)
        if not (path / 'metrics.json').is_file():
            self.pending.add(str(path / 'metrics.json'))
            return None
        evaluation = self.read(path / 'eval_config.json')
        identity = evaluation['identity']
        expected = {'scene': scene, 'candidate': candidate, 'split': split}
        if new:
            expected.update(dataset=dataset, seed=seed, protocol_sha256=self.protocol_hash,
                            plan_version=self.cfg['plan_version'])
        require(all(identity.get(k) == v for k, v in expected.items()), f'Eval identity mismatch: {path}')
        expected_files = {str(Path(p).resolve()): self.hash(p) for p in files}
        require(identity['files'] == expected_files, f'Eval deployment mismatch: {path}')
        examples = self.data[dataset][scene][split]
        expected_config = {'example_ids': [e.example_id for e in examples],
                           'schema_types': self.data[dataset][scene]['types'],
                           'examples_sha256': examples_hash(examples),
                           'prompt_parser_sha256': self.hash(ROOT / 'scfc_lora/span_prompt.py'),
                           'metric_sha256': self.hash(ROOT / 'scfc_lora/span_metrics.py'),
                           'batch_size': self.cfg['eval_batch'], 'max_length': self.cfg['max_length'],
                           'max_new_tokens': self.cfg['max_new_tokens']}
        require(all(evaluation.get(k) == v for k, v in expected_config.items()), f'Eval configuration mismatch: {path}')
        precision = evaluation['precision']
        require(precision['matmul_precision'] == 'highest'
                and all(precision[k] is False for k in ('matmul_allow_tf32', 'cudnn_allow_tf32', 'autocast_enabled')),
                f'Eval precision mismatch: {path}')
        rows_path = path / 'predictions.jsonl'
        before = self.hash(rows_path)
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        require(len(rows) == len(examples), f'Incomplete predictions: {path}')
        reparsed = []
        for index, (row, example) in enumerate(zip(rows, examples)):
            where = f'{path}:{index + 1}'
            require(row['example_id'] == example.example_id and row['scene_id'] == scene
                    and row['text'] == example.text and row['token_count'] == len(example.tokens),
                    f'Row identity mismatch: {where}')
            gold = [vars(entity) for entity in example.entities]
            require(gold_signature(row['gold_entities']) == gold_signature(gold), f'Dataset gold mismatch: {where}')
            parsed, syntax, structure = reparse(row['raw_generation'])
            require(parsed == row['parsed_prediction'] and syntax == row['json_syntax_valid']
                    and structure == row['json_structure_valid'], f'Raw/parser mismatch: {where}')
            require(row['generated_tokens'] == len(row['generated_token_ids'])
                    and row['hit_max_new_tokens'] == (len(row['generated_token_ids']) >= self.cfg['max_new_tokens']),
                    f'Generation length metadata mismatch: {where}')
            reparsed.append({**row, 'parsed_prediction': parsed})
        computed = compute_span_metrics(reparsed, expected_config['schema_types'])
        stored = self.read(path / 'metrics.json')
        require(computed['samples'] == stored['samples'], f'Sample count mismatch: {path}')
        for metric in ('entity_set', 'span_multiset'):
            for key in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1'):
                require(math.isclose(computed[metric][key], stored[metric][key], rel_tol=0, abs_tol=1e-12),
                        f'Raw metric mismatch: {path}/{metric}/{key}')
        require(digest(rows_path) == before, f'Completed predictions changed during audit: {path}')
        self.units[path] = computed
        family = str(path.relative_to(self.root)).split('/')[0] if new else 'historical'
        self.counts[family + '_units'] += 1
        self.counts[family + '_rows'] += len(rows)
        if new:
            self.counts['new_' + split + '_rows'] += len(rows)
        return computed

    def frozen_inputs(self):
        frozen = self.read(self.root / 'm0_frozen.json')
        require(frozen['ready_for_formal_runs'] and frozen['protocol_sha256'] == self.protocol_hash,
                'Protocol does not match M0')
        self.bound_hashes(frozen['frozen_files'])
        self.counts['m0_files'] = len(frozen['frozen_files'])
        self.bound_hashes(self.read(self.root / 'input_manifest.json')['files'])
        require(self.read(self.root / 'protocol_addendum.json') == self.cfg, 'Protocol addendum differs')
        require(all((self.root / 'execution_amendments' / f'R203{x}.json').is_file() for x in 'ABCDE'),
                'Registered execution amendment missing')
        for path in sorted((self.root / 'execution_amendments').glob('R203?.json')):
            amendment = self.read(path)
            require(amendment['original_protocol_sha256'] == self.protocol_hash
                    and amendment['original_m0_sha256'] == self.hash(self.root / 'm0_frozen.json'),
                    f'Amendment original identity differs: {path}')
            self.bound_hashes(amendment['new_file_sha256'])
            self.counts['amendments'] += 1

    def historical(self):
        """All original registered tests plus val inputs used in sensitivity analysis."""
        for dataset, frozen in self.old_freeze.items():
            for seed in self.cfg[f'{dataset}_seeds']:
                base = self.old / dataset / f'seed_{seed}'
                for scene, candidates in frozen['test_union'][str(seed)].items():
                    for candidate in candidates:
                        directory = (base / scene / candidate if candidate[0] in ('i', 'r')
                                     else base / 'merges' / candidate / scene) / 'test'
                        self.check(directory, self.unit, directory, dataset, seed, scene, candidate, 'test',
                                   self.old_paths(dataset, seed, scene, candidate))
                    for candidate in (('i8', 'r0') if scene == frozen['source'] else ('i8', 'r2', 'r4')):
                        directory = base / scene / candidate / 'val'
                        self.check(directory, self.unit, directory, dataset, seed, scene, candidate, 'val',
                                   self.old_paths(dataset, seed, scene, candidate))

    def counterfactuals(self):
        marker = self.maybe(self.root / 'counterfactual/freeze_complete.json')
        if marker is None:
            return
        require(marker['status'] == 'complete', 'Counterfactual freeze not complete')
        for key, filename in [('test_freeze_sha256', 'test_freeze.json'), ('storage_records_sha256', 'storage_records.json')]:
            require(marker[key] == self.hash(self.root / 'counterfactual' / filename), f'Counterfactual binding mismatch: {key}')
        freeze = self.read(self.root / 'counterfactual/test_freeze.json')
        require(freeze['protocol_sha256'] == self.protocol_hash and freeze['selection_split'] == 'val', 'Counterfactual identity differs')
        self.bound_hashes(freeze['decisions']['input_sha256'])
        records = self.read(self.root / 'counterfactual/storage_records.json')
        require(set(records) == set(self.data), 'Counterfactual dataset set differs')
        for dataset, seeds in records.items():
            require(set(seeds) == set(map(str, self.cfg[f'{dataset}_seeds'])), 'Counterfactual seed set differs')
            for seed, policies in seeds.items():
                expected = freeze['decisions']['datasets'][dataset]['seeds'][seed]['policies']
                require(set(policies) == set(expected), 'Counterfactual policy set differs')
                root = self.root / 'counterfactual/deployments' / dataset / f'seed_{seed}'
                scenes = self.data[dataset]
                ref = self.route(root / 'I8/manifest.json', self.old, dict.fromkeys(scenes, 'i8'),
                                 [self.old_paths(dataset, seed, scene, 'i8')[0] for scene in scenes])
                require(ref is not None, 'Counterfactual reference route missing')
                for policy, record in policies.items():
                    choices = expected[policy]['choices']
                    require(record['choices'] == choices and Path(record['file_root']).resolve() == self.old,
                            'Counterfactual storage choices/root differ')
                    path = root / policy / 'manifest.json'
                    require(Path(record['manifest_path']).resolve() == path and self.hash(path) == record['manifest_sha256'],
                            'Counterfactual manifest identity differs')
                    files = {p.resolve() for scene, candidate in choices.items()
                             for p in self.old_paths(dataset, seed, scene, candidate)}
                    cost = self.route(path, self.old, choices, files)
                    require(cost is not None, 'Counterfactual route missing')
                    receipts = {Path(row['path']).resolve(): row for row in record['files']['files']}
                    require(set(receipts) == files and len(receipts) == len(record['files']['files']), 'Receipt file inventory differs')
                    for p, row in receipts.items():
                        measured = self.package(p)
                        require(row['file_bytes'] == measured['file'] and row['parameter_payload_bytes'] == measured['payload'],
                                f'Receipt byte mismatch: {p}')
                    for key, value in cost.items():
                        require(record[key] == value, f'Counterfactual real cost differs: {dataset}/{seed}/{policy}/{key}')
                    require(record['files']['parameter_payload_bytes'] == cost['payload_bytes']
                            and record['files']['file_bytes'] == cost['package_bytes'] - cost['routing_manifest_bytes'],
                            'Counterfactual package subtotal differs')
                    for kind in ('payload', 'package'):
                        require(record[f'reference_{kind}_bytes'] == ref[f'{kind}_bytes'], 'Reference cost differs')
                        require(math.isclose(record[f'{kind}_savings'], 1 - cost[f'{kind}_bytes'] / ref[f'{kind}_bytes'],
                                             rel_tol=0, abs_tol=1e-12), 'Savings differs')
                    self.counts['counterfactual_storage_records'] += 1
        for unit in freeze['missing_units']:
            dataset, seed, scene, candidate = (unit[k] for k in ('dataset', 'seed', 'scene', 'candidate'))
            self.bound_hashes(unit['deployment_sha256'])
            directory = self.root / 'postreview_predictions' / dataset / f'seed_{seed}' / scene / candidate / 'test'
            self.check(directory, self.unit, directory, dataset, seed, scene, candidate, 'test',
                       self.old_paths(dataset, seed, scene, candidate), True)
        for dataset, seed in {(x['dataset'], x['seed']) for x in freeze['missing_units']}:
            self.marker(self.root / 'postreview_predictions' / dataset / f'seed_{seed}/test_complete.json', dataset, seed)

    def ranks(self):
        for dataset, ranks in self.cfg['rank_sweep'].items():
            for seed in self.cfg[f'{dataset}_seeds']:
                base = self.root / 'rank_sweep' / dataset / f'seed_{seed}'
                for rank in ranks:
                    trained = self.marker(base / f'i{rank}_train_complete.json', dataset, seed, rank)
                    freeze = self.maybe(base / f'i{rank}_test_freeze.json')
                    self.marker(base / f'i{rank}_test_complete.json', dataset, seed, rank)
                    paths = []
                    if freeze is not None:
                        require(freeze['identity'] == {'protocol_sha256': self.protocol_hash, 'dataset': dataset,
                            'seed': seed, 'plan_version': self.cfg['plan_version'], 'rank': rank}
                            and freeze['selection'] == 'fixed_rank_final_checkpoint_no_dev_selection'
                            and set(freeze['files']) == set(self.data[dataset]), 'Rank freeze differs')
                    for scene, examples in self.data[dataset].items():
                        candidate = f'i{rank}'
                        directory = base / scene / candidate
                        path = directory / 'deploy.pt'
                        paths.append(path)
                        if not path.is_file():
                            self.pending.add(str(path))
                            continue
                        train = self.read(directory / 'train_config.json')
                        memory = self.read(directory / 'train_memory.json')
                        require(all(train[k] == self.cfg[k] for k in ('model_path', 'alpha', 'dropout', 'lr', 'train_batch', 'max_length')),
                                f'Training protocol differs: {directory}')
                        require(train['identity'] == {'dataset': dataset, 'scene': scene, 'candidate': candidate,
                                'examples_sha256': examples_hash(examples['train']),
                                'prompt_target_sha256': self.hash(ROOT / 'scfc_lora/span_prompt.py')},
                                f'Training data/prompt identity differs: {directory}')
                        require(train['rank'] == rank and train['steps'] == self.cfg[f'{dataset}_steps']
                                and train['seed'] == stable_seed(dataset, scene, candidate, seed)
                                and train['identity']['examples_sha256'] == examples_hash(examples['train'])
                                and memory['status'] == 'completed' and memory['completed_steps'] == train['steps'],
                                f'Training identity/completion differs: {directory}')
                        train_metrics = self.maybe(directory / 'train_metrics.json')
                        if train_metrics is not None:
                            require(train_metrics['steps'] == train['steps'] and train_metrics['seed'] == train['seed'],
                                    f'Training metric identity differs: {directory}')
                        # The frozen trainer only emits train_fp32.pt for I8.
                        # Independent I2/I4/I5 require their actual BF16 receipt.
                        receipt = self.read(directory / 'deployment.json')
                        package = self.package(path)
                        require(receipt['sha256'] == package['sha256'] and receipt['file_bytes'] == package['file']
                                and receipt['parameter_payload_bytes'] == package['payload'],
                                f'Training deployment receipt differs: {directory}')
                        log = directory / 'train.jsonl'
                        steps = [json.loads(line) for line in log.read_text().splitlines()]
                        self.hash(log)
                        require([row['step'] for row in steps] == list(range(1, train['steps'] + 1))
                                and all(math.isfinite(row['loss']) for row in steps),
                                f'Training step sequence differs: {directory}')
                        self.counts['rank_models'] += 1
                        self.counts['rank_training_steps'] += len(steps)
                        if trained is not None:
                            require(trained['deployment_sha256'][scene] == self.hash(path), 'Training marker package differs')
                        if freeze is None:
                            continue
                        row = freeze['files'][scene]
                        require(Path(row['path']).resolve() == path and row['sha256'] == self.hash(path)
                                and row['example_ids'] == [e.example_id for e in examples['test']], 'Rank frozen package/data differs')
                        self.check(directory / 'test', self.unit, directory / 'test', dataset, seed, scene,
                                   candidate, 'test', [path], True)
                    self.route(self.root / 'rank_sweep' / dataset / 'deployments' / f'seed_{seed}' / f'I{rank}/manifest.json',
                               self.root, dict.fromkeys(self.data[dataset], f'i{rank}'), paths)

    def dare(self):
        specs = default_dare_configs(self.cfg['b1_mode'])
        expected_names = {dare_config_id(**s) for s in specs}
        dev_specs = [s for s in specs if self.cfg['b1_mode'] == 'full' or s['rank'] != 8]
        frozen = self.maybe(self.root / 'dare/test_freeze.json')
        if frozen is not None:
            require(frozen['protocol_sha256'] == self.protocol_hash and frozen['selection_split'] == 'val'
                    and set(frozen['seeds']) == set(map(str, self.cfg['crossner_seeds']))
                    and frozen['tie_rule'] == 'macro_entity desc, p asc, lambda asc', 'DARE freeze identity differs')
            self.bound_hashes(frozen['dev_inputs'])
            self.bound_hashes(frozen['deployment_sha256'])
        for seed in self.cfg['crossner_seeds']:
            base = self.root / 'dare' / f'seed_{seed}'
            build = self.marker(base / 'build_complete.json', 'crossner', seed)
            if build is not None:
                require(set(build['candidates']) == expected_names, 'DARE build configuration grid differs')
                require(set(build['identity']['source_training_sha256']) == set(self.data['crossner']),
                        'DARE source scene set differs')
                self.bound_hashes({str(self.old / 'crossner' / f'seed_{seed}' / scene / 'i8/train_fp32.pt'): value
                                   for scene, value in build['identity']['source_training_sha256'].items()})
                diag = build['diagnostics']
                require(diag['svd_dtype'] == 'torch.float32' and diag['svd_driver'] == 'gesvd'
                        and diag['svd_calls'] == 128 and diag['allow_cpu_for_tests'] is False
                        and diag['tf32_allowed_during_build'] is False, 'DARE numerical build path differs')
                for name, receipt in build['candidates'].items():
                    path = base / name / 'deploy.pt'
                    actual = self.package(path)
                    require(receipt['sha256'] == actual['sha256'] and receipt['file_bytes'] == actual['file']
                            and receipt['parameter_payload_bytes'] == actual['payload'], 'DARE build receipt differs')
            self.marker(base / 'val_complete.json', 'crossner', seed)
            val = self.maybe(base / 'val_results.json')
            if val is not None:
                require(val['identity'] == {'protocol_sha256': self.protocol_hash, 'dataset': 'crossner',
                                           'seed': seed, 'plan_version': self.cfg['plan_version']},
                        'DARE validation identity differs')
            scores = {}
            for spec in dev_specs:
                name = dare_config_id(**spec)
                per_scene = {}
                for scene in self.data['crossner']:
                    directory = base / name / scene / 'val'
                    metrics = self.check(directory, self.unit, directory, 'crossner', seed, scene, name, 'val',
                                         [base / name / 'deploy.pt'], True)
                    if metrics is not None:
                        per_scene[scene] = metrics
                if len(per_scene) == len(self.data['crossner']):
                    scores[name] = mean(value['entity_set']['f1'] for value in per_scene.values())
                    if val is not None and name in val['candidates']:
                        self.aggregate(val['candidates'][name], per_scene, f'DARE dev {seed}/{name}')
            if frozen is None:
                continue
            require(val is not None and val['complete'] and len(scores) == len(dev_specs), 'DARE froze incomplete dev grid')
            require(set(val['candidates']) == set(scores), 'DARE dev result grid differs')
            require(set(frozen['seeds'][str(seed)]) == {'8', '16', '18'}, 'DARE frozen output ranks differ')
            tests = self.maybe(base / 'test_results.json')
            if tests is not None:
                require(tests['identity'] == val['identity'], 'DARE test aggregate identity differs')
                if not tests['complete']:
                    self.pending.add(str(base / 'test_results.json') + ': incomplete')
            for rank in self.cfg['dare_output_ranks']:
                if rank == 8 and self.cfg['b1_mode'] == 'matched_only':
                    expected = dare_config_id(.5, 1., 8)
                else:
                    candidates = [s for s in dev_specs if s['rank'] == rank]
                    best = min(candidates, key=lambda s: (-scores[dare_config_id(**s)], s['drop_rate'], s['lambda_value']))
                    expected = dare_config_id(**best)
                selected = frozen['seeds'][str(seed)][str(rank)]['candidate']
                require(selected == expected, 'DARE selection differs from complete dev grid/tie rule')
                selection = frozen['seeds'][str(seed)][str(rank)]
                require(dare_config_id(**selection['config']) == selected and selection['config']['rank'] == rank,
                        'DARE selected configuration differs')
                if rank != 8 or self.cfg['b1_mode'] == 'full':
                    require(selection['dev_macro_entity_f1'] == scores[selected], 'DARE selected dev score differs')
                else:
                    require(selection['calibrated'] is False, 'DARE fixed r8 incorrectly marked calibrated')
                per_scene = {}
                for scene in self.data['crossner']:
                    directory = base / selected / scene / 'test'
                    metrics = self.check(directory, self.unit, directory, 'crossner', seed, scene, selected, 'test',
                                         [base / selected / 'deploy.pt'], True)
                    if metrics is not None:
                        per_scene[scene] = metrics
                if tests is not None and selected in tests['candidates'] and len(per_scene) == len(self.data['crossner']):
                    self.aggregate(tests['candidates'][selected], per_scene, f'DARE test {seed}/{selected}')
                self.route(self.root / 'dare/deployments' / f'seed_{seed}' / f'DARE-r{rank}/manifest.json',
                           self.root, dict.fromkeys(self.data['crossner'], selected), [base / selected / 'deploy.pt'])
            completed = self.marker(base / 'test_complete.json', 'crossner', seed)
            if completed is not None:
                require(tests is not None and tests['complete'] and set(tests['candidates']) == {
                    row['candidate'] for row in frozen['seeds'][str(seed)].values()}, 'DARE test result inventory differs')
        for path in (self.root / 'dare').glob('seed_*/*/*/test/predictions.jsonl'):
            require(path.parent.resolve() in self.expected_new_tests, f'Unfrozen DARE test output: {path}')

    def statistics(self):
        marker = self.maybe(self.root / 'statistics/bootstrap_complete.json')
        if marker is not None:
            require(marker['status'] == 'complete' and marker['reps'] == self.cfg['bootstrap_reps']
                    and marker['seed'] == self.cfg['bootstrap_seed'], 'Bootstrap marker differs')
        for name in ('cluster_bootstrap_test', 'validation_noise_crossner', 'validation_noise_fewnerd'):
            value = self.maybe(self.root / 'statistics' / f'{name}.json')
            if value is not None:
                require(value['replicates'] == self.cfg['bootstrap_reps'] and value['rng_seed'] == self.cfg['bootstrap_seed'],
                        f'Statistics configuration differs: {name}')
                self.bound_hashes(value['input_sha256'])
                if name == 'cluster_bootstrap_test':
                    require(value['independent_confirmation'] is False and value['unique_text_clusters'] == 5055,
                            'Cluster scope/count differs')

    def final_reports(self):
        manifest = self.maybe(self.root / 'tables/reporting_manifest.json')
        if manifest is None:
            return
        require(manifest['protocol_sha256'] == self.protocol_hash, 'Final reporting protocol differs')
        if manifest['status'] == 'pending':
            self.pending.add('Final reporting manifest remains pending')
            return
        require(manifest['status'] == 'complete', 'Invalid reporting manifest status')
        require(manifest['m0_frozen_sha256'] == self.hash(self.root / 'm0_frozen.json'), 'Reporting M0 binding differs')
        self.bound_hashes(manifest['outputs_sha256'])
        require(manifest['script_sha256'] == self.hash(manifest['script_path']), 'Reporting wrapper changed')
        expected_routes = {('rank_sweep', dataset, seed, rank) for dataset, ranks in self.cfg['rank_sweep'].items()
                           for seed in self.cfg[f'{dataset}_seeds'] for rank in ranks}
        expected_routes |= {('dare', 'crossner', seed, rank) for seed in self.cfg['crossner_seeds']
                            for rank in self.cfg['dare_output_ranks']}
        routes = manifest['deployment_manifests']
        require(len(routes) == len(expected_routes) and {
            (r['family'], r['dataset'], r['seed'], r['rank']) for r in routes} == expected_routes,
            'Reporting route inventory differs')
        for row in routes:
            path = Path(row['path'])
            require(row['status'] == 'complete' and row['sha256'] == self.hash(path)
                    and row['routing_manifest_bytes'] == path.stat().st_size, 'Reporting route binding differs')
        # Recompute saved JSON/CSV with the frozen CPU report functions after the
        # separate raw/parser/identity/storage checks above. Never export routes.
        from scfc_lora.review_supplement.reporting import summarize_rank_sweep, summarize_dare
        from scfc_lora.review_supplement.analysis import evaluate_counterfactuals
        import runpy
        wrapper = runpy.run_path(str(ROOT / 'scripts/analyze_review_supplement.py'))
        cf = self.read(self.root / 'counterfactual/test_freeze.json')
        reports = {'counterfactuals': evaluate_counterfactuals(self.old, self.root, cf['decisions'],
                    self.read(self.root / 'counterfactual/storage_records.json')),
                   'rank_sweep': summarize_rank_sweep(self.old, self.root, self.cfg),
                   'dare': summarize_dare(self.old, self.root, self.cfg)}
        reports['counterfactuals']['status'] = 'complete'
        import csv
        for family, computed in reports.items():
            path = self.root / ('statistics/counterfactuals.json' if family == 'counterfactuals' else f'tables/{family}.json')
            require(str(path) in manifest['outputs_sha256'], f'Final manifest omits report: {path}')
            saved = self.read(path)
            saved.pop('reporting_provenance', None)
            require(saved == computed and saved['status'] == 'complete', f'Report differs from raw recomputation: {family}')
            populations, scenes = wrapper['csv_rows'](family, computed)
            for label, rows in [('populations', populations), ('scenes', scenes)]:
                path = self.root / 'tables' / f'{family}_{label}.csv'
                require(str(path) in manifest['outputs_sha256'], f'Final manifest omits CSV: {path}')
                with path.open(newline='') as handle:
                    actual = list(csv.DictReader(handle))
                expected = [{k: '' if v is None else str(v) for k, v in row.items()} for row in rows]
                require(actual == expected, f'CSV differs from report: {path}')
        self.counts['final_reports'] = len(reports)

    def run(self):
        for label in ('frozen_inputs', 'historical', 'counterfactuals', 'ranks', 'dare', 'statistics', 'final_reports'):
            self.check(label, getattr(self, label))
        require_count = self.cfg['expected_new_training_models']
        if self.counts['rank_models'] != require_count:
            self.pending.add(f'rank_models: {self.counts["rank_models"]}/{require_count}')
        if self.counts['rank_training_steps'] != self.cfg['expected_new_training_steps']:
            self.pending.add(f'rank_training_steps: {self.counts["rank_training_steps"]}/{self.cfg["expected_new_training_steps"]}')
        for split in ('val', 'test'):
            expected = self.cfg['expected_new_dev_rows' if split == 'val' else 'expected_new_test_rows']
            if self.counts['new_' + split + '_rows'] != expected:
                self.pending.add(f'new_{split}_rows: {self.counts["new_" + split + "_rows"]}/{expected}')
        if not self.errors and not self.pending:
            for path, expected in self.hashes.items():
                if digest(path) != expected:
                    self.errors.append({'check': 'stable_final_read_set', 'type': 'ValueError',
                                        'message': f'Input changed during audit: {path}'})
        if digest(__file__) != SCRIPT_SHA256:
            self.errors.append({'check': 'audit_script', 'type': 'ValueError',
                                'message': 'Audit script changed while executing; rerun the stable script'})
        # Freeze the read set in the receipt; it records active-run scope rather
        # than silently upgrading a partial snapshot to full acceptance.
        status = 'fail' if self.errors else 'pending' if self.pending else 'complete'
        return {'status': status, 'integrity_status': 'FAIL' if self.errors else 'PENDING' if self.pending else 'PASS',
                'scope': 'deterministic artifact consistency; no semantic independence or model reexecution claim',
                'script_path': str(Path(__file__).resolve()), 'script_sha256': SCRIPT_SHA256,
                'campaign': str(self.root), 'protocol_sha256': self.protocol_hash,
                'started_at_utc': self.started_at,
                'finished_at_utc': datetime.now(timezone.utc).isoformat(), 'counts': dict(self.counts),
                'errors': self.errors, 'pending': sorted(self.pending), 'input_sha256': self.hashes,
                'not_checked': ['token IDs redecoded through tokenizer', 'fresh model execution',
                                'bootstrap Monte Carlo rerun', 'complete failed-job compute ledger',
                                'figure/rendered-paper claim audit', 'independent semantic review']}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--output', type=Path, help='Optional new audit JSON receipt; never overwrite')
    args = parser.parse_args()
    result = Audit(args.campaign).run()
    if args.output is not None:
        with args.output.open('x') as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'input_sha256'}, ensure_ascii=False, indent=2))
    return 1 if result['status'] == 'fail' or args.require_complete and result['status'] != 'complete' else 0


if __name__ == '__main__':
    raise SystemExit(main())
