"""Real-formula toy witnesses for untruncated post-review merge diagnostics."""
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scfc_lora.lora_composition import ComposedLM
from scfc_lora.review_followup import dense
from scfc_lora.review_supplement.dare import dare_config_id, dare_packages, drop_and_rescale, mask_uniform
from scfc_lora.supplement.merges import ta_packages
from scfc_lora.supplement.packages import dense_delta
from scfc_lora.supplement.runtime import atomic_json, file_hash


def sources():
    generator = torch.Generator().manual_seed(729)
    return {scene: {'kind': 'lora', 'format_version': 1, 'metadata': {}, 'modules': {
        'q_proj': {'A': torch.randn(2, 9, generator=generator),
                   'B': torch.randn(7, 2, generator=generator), 'scale': scale}}}
            for scene, scale in [('ai', 2.0), ('music', 0.5), ('science', 3.0)]}


def specs():
    return [{'name': 'ta_l1_dense', 'drop_rate': 0., 'lambda_value': 1.},
            {'name': 'dare_p0p3_l1_dense', 'drop_rate': .3, 'lambda_value': 1.}]


def test_real_formula_p0_and_masked_dense_updates_without_truncation():
    inputs = sources()
    state = torch.random.get_rng_state().clone()
    outputs, report = dense.build_dense_candidates(inputs, specs(), seed=13, device='cpu',
                                                   ranks=(2, 4), allow_cpu_for_tests=True)
    assert torch.equal(state, torch.random.get_rng_state())
    independent_ta = torch.stack([dense_delta(inputs[s])['q_proj'] for s in sorted(inputs)]).mean(0)
    torch.testing.assert_close(outputs['ta_l1_dense']['q_proj'], independent_ta)
    matrix = torch.zeros_like(independent_ta)
    for scene in sorted(inputs):
        delta = dense_delta(inputs[scene])['q_proj']
        uniform = mask_uniform(delta.shape, seed=13, source=scene, module='q_proj')
        matrix.add_(drop_and_rescale(delta, uniform, .3), alpha=1 / len(inputs))
    assert torch.equal(outputs['dare_p0p3_l1_dense']['q_proj'], matrix)
    assert report['svd_calls'] == 1  # Only p=0; nine/other grids reuse its decomposition.
    assert len(report['per_module']['q_proj']['p0_truncated']) == 6
    assert report['numerical_witness_passed']
    assert report['max_errors']['dense_relative'] < 1e-6
    assert report['max_errors']['fp32_truncated_relative'] < 1e-4
    assert report['max_errors']['bf16_deployment_relative'] < 1e-2
    assert 'arithmetic' in report['precision_caveat']


def test_historical_package_reconstruction_crosscheck_and_source_immutability():
    inputs = sources()
    before = {s: {k: v.clone() if isinstance(v, torch.Tensor) else v
                  for k, v in p['modules']['q_proj'].items()} for s, p in inputs.items()}
    configs = [{'drop_rate': .3, 'lambda_value': 1., 'rank': rank} for rank in (2, 4)]
    old_dare, old_diag = dare_packages(inputs, seed=13, svd_device='cpu', configs=configs,
                                      allow_cpu_for_tests=True)
    old_ta_grid = ta_packages(inputs, ranks=(2, 4), lambdas=(.5, 1, 2), svd_device='cpu')
    old_ta = {dense._ta_name(value, rank): package for value, ranks in old_ta_grid.items()
              for rank, package in ranks.items()}
    _, report = dense.build_dense_candidates(inputs, specs(), seed=13, device='cpu', ranks=(2, 4),
                                             allow_cpu_for_tests=True, old_dare=old_dare,
                                             old_ta=old_ta, old_diagnostics=old_diag)
    module = report['per_module']['q_proj']
    historical = module['candidates']['dare_p0p3_l1_dense']['historical_low_rank']
    assert set(historical) == {dare_config_id(.3, 1., rank) for rank in (2, 4)}
    assert all(v['relative_frobenius_difference'] < 1e-6 for v in historical.values())
    assert all(v['recomputed_ta_vs_saved_ta']['exact_equal'] for v in module['historical_ta'].values())
    for scene, original in before.items():
        for key, value in original.items():
            current = inputs[scene]['modules']['q_proj'][key]
            assert torch.equal(current, value) if isinstance(value, torch.Tensor) else current == value


def test_dense_serialization_and_bf16_base_forward_are_additive(tmp_path):
    generator = torch.Generator().manual_seed(69)
    update = torch.randn(7, 9, generator=generator)
    path = tmp_path / 'dense_fp32.pt'
    metadata = {'identity': {'seed': 13}, 'candidate': specs()[0]}
    receipt = dense.save_dense_package(path, {'q_proj': update}, metadata)
    package = dense.load_dense_package(path)
    assert receipt['sha256'] == file_hash(path)
    assert receipt['parameter_payload_bytes'] == 4 * 7 * 9
    assert receipt['roundtrip_per_module']['q_proj']['exact_equal']
    assert package['metadata'] == metadata
    with pytest.raises(FileExistsError):
        dense.save_dense_package(path, {'q_proj': update}, metadata)
    model = nn.Module()
    model.q_proj = nn.Linear(9, 7, bias=False, dtype=torch.bfloat16)
    original_base = model.q_proj.weight.detach().clone()
    composed = ComposedLM(model, tokenizer=None, device='cpu')
    dense.install_dense(composed, package)
    slot = composed.modules['q_proj'].slots['dense_diagnostic']
    assert slot.update.dtype == torch.float32
    assert not list(slot.parameters())
    x = torch.randn(2, 3, 9, generator=generator).bfloat16()
    expected = F.linear(x, original_base) + F.linear(x.float(), update).to(x.dtype)
    assert torch.equal(composed.model.q_proj(x), expected)
    assert torch.equal(composed.modules['q_proj'].base.weight, original_base)


def test_cpu_formal_path_invalid_specs_and_incompatible_dense_packages_rejected():
    with pytest.raises(ValueError, match='CUDA'):
        dense.build_dense_candidates(sources(), specs(), seed=13, device='cpu', ranks=(2,))
    for bad in [[dict(specs()[0], name='../escape')], [specs()[1]],
                [dict(specs()[0], drop_rate=1.)], [dict(specs()[0], lambda_value=0.)],
                [specs()[0], specs()[0]]]:
        with pytest.raises(ValueError):
            dense.build_dense_candidates(sources(), bad, seed=13, device='cpu', ranks=(2,),
                                          allow_cpu_for_tests=True)
    with pytest.raises(ValueError):
        dense.DenseDeltaSlot(torch.ones(3, 4).bfloat16())
    with pytest.raises(ValueError):
        dense.DenseDeltaSlot(torch.full((3, 4), float('nan')))


def test_zero_matrix_comparison_is_explicit():
    result = dense.matrix_error(torch.zeros(3, 4), torch.zeros(3, 4))
    assert result['zero_reference'] and result['exact_equal']
    assert result['relative_frobenius'] == 0


def test_dev_runner_is_val_only_and_completion_detects_changed_evidence(monkeypatch, tmp_path):
    old, review, campaign = tmp_path / 'old', tmp_path / 'review', tmp_path / 'new'
    scenes = {scene: {'val': [SimpleNamespace(example_id=f'{scene}:dev:0')], 'types': ['person']}
              for scene in ('ai', 'music')}
    cfg = {'old_campaign': str(old), 'review_campaign': str(review), 'crossner_seeds': [13],
           'dense_candidates': {'13': [specs()[0]]}, 'model_path': 'local', 'eval_batch': 256,
           'max_length': 384, 'max_new_tokens': 160}
    for scene in scenes:
        path = old / 'crossner' / 'seed_13' / scene / 'i8' / 'train_fp32.pt'
        path.parent.mkdir(parents=True)
        path.write_text(f'toy source {scene}')
    atomic_json(review / 'dare' / 'test_freeze.json', {'toy_old_selection': True})
    def context(*_):
        return {'protocol_sha256': 'toy_protocol', 'seed': 13, 'dataset': 'crossner'}

    common = SimpleNamespace(context=context, scene_data=lambda *_: scenes,
                             read=lambda p: json.loads(p.read_text()), write_once=atomic_json)
    monkeypatch.setitem(sys.modules, 'scfc_lora.review_followup.common', common)
    identity = dense._identity(campaign, cfg, 13, sorted(scenes))
    out = campaign / 'dense_diagnostics' / 'seed_13'
    spec = specs()[0]
    package_path = out / 'candidates' / spec['name'] / 'dense_fp32.pt'
    receipt = dense.save_dense_package(package_path, {'q_proj': torch.ones(3, 4)},
                                       {'identity': identity, 'candidate': spec})
    atomic_json(out / 'p0_numerical_audit.json', {'toy': True})
    atomic_json(out / 'build_complete.json', {'status': 'complete', 'identity': identity,
        'candidates': {spec['name']: receipt},
        'numerical_audit_sha256': file_hash(out / 'p0_numerical_audit.json')})
    monkeypatch.setattr(torch.cuda, 'init', lambda: None)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda _: None)
    monkeypatch.setattr(dense, 'build_model', lambda _: object())
    monkeypatch.setattr(dense, 'clear_slots', lambda _: None)
    monkeypatch.setattr(dense, 'install_dense', lambda *_: None)
    monkeypatch.setattr(dense, 'precision_settings', lambda: {'toy': True})
    evaluated = []

    def evaluate(_model, examples, types, output, **kwargs):
        evaluated.append((examples, kwargs))
        assert kwargs['identity']['split'] == 'val'
        assert kwargs['batch_size'] == 256
        assert output.name == 'val'
        metrics = {'samples': len(examples), 'entity_set': {'f1': .5}, 'span_multiset': {'f1': .2}}
        atomic_json(output / 'metrics.json', metrics)
        return metrics

    monkeypatch.setattr(dense, 'evaluate', evaluate)
    result = dense.dev_run(campaign, cfg, 13)
    assert result['status'] == 'complete' and result['samples'] == 2
    assert len(evaluated) == 2
    assert dense.dev_run(campaign, cfg, 13) == result
    assert len(evaluated) == 2
    aggregate = out / 'dev_results.json'
    aggregate.write_text('{}')
    with pytest.raises(ValueError, match='aggregate changed'):
        dense.dev_run(campaign, cfg, 13)
