"""Small genuine-author API checks for complete-model conversion and persistence."""
import copy
import os
from pathlib import Path

import pytest
import torch
from torch import nn

from scfc_lora.author_full_model.core import (
    convert_lora, load_full_overlay, merge_full_models, move_for_inference, parameter_manifest,
    parameter_manifest_sha256, save_full_overlay, single_full_model, tensor_sha256,
)
from scfc_lora.official_dare.bridge import DEFAULT_UPSTREAM, OFFICIAL_COMMIT, _load_official


class TinyFullModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(5, 3)
        self.q_proj = nn.Linear(3, 3, bias=False)
        self.head = nn.Linear(3, 5, bias=False)
        self.head.weight = self.embedding.weight
        self.register_buffer('position', torch.arange(3))
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(15).reshape(5, 3) / 16)
            self.q_proj.weight.copy_(torch.eye(3) * .5)

    def forward(self, ids):
        return self.head(self.q_proj(self.embedding(ids)))


@pytest.fixture
def upstream():
    path = Path(os.environ.get('OFFICIAL_DARE_SOURCE', str(DEFAULT_UPSTREAM)))
    if not path.exists():
        pytest.skip('Pinned author checkout missing; set OFFICIAL_DARE_SOURCE')
    return path


def package(value=0.125):
    return {'kind': 'lora', 'modules': {'q_proj': {
        'A': torch.tensor([[1., 2., 3.]]), 'B': torch.full((3, 1), value), 'scale': 2.}}}


def test_conversion_creates_complete_model_and_preserves_base_and_ties():
    base = TinyFullModel()
    before = parameter_manifest(base)
    result = convert_lora(base, package())
    assert type(result) is TinyFullModel
    assert result.head.weight is result.embedding.weight
    assert parameter_manifest(base) == before
    assert torch.equal(result.embedding.weight, base.embedding.weight)
    assert torch.equal(result.q_proj.weight, base.q_proj.weight + package()['modules']['q_proj']['B'] @ package()['modules']['q_proj']['A'] * 2)
    assert not any('Slot' in type(m).__name__ for m in result.modules())


def test_official_full_model_p0_is_average_with_all_original_names(upstream):
    base = TinyFullModel()
    sources = [convert_lora(base, package(x)) for x in (.125, .25, .375)]
    expected = {name: torch.stack([dict(s.named_parameters())[name] for s in sources]).mean(0)
                for name, _ in base.named_parameters()}
    before_rng = torch.random.get_rng_state().clone()
    result, audit = merge_full_models(base, sources, 0, upstream_path=upstream)
    assert result is base
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert audit['input_inventory']['parameter_order'] == ['embedding.weight', 'q_proj.weight']
    assert audit['input_inventory']['full_parameter_count'] == 24
    assert audit['mask_apply_method'] == 'average_merging'
    assert audit['zero_reference'] is False
    assert audit['exclude_param_names_regex'] == []
    assert set(audit['output_parameters']) == {'embedding.weight', 'q_proj.weight', 'head.weight'}
    assert all(torch.equal(value, expected[name]) for name, value in result.named_parameters())


def test_full_parameters_consume_native_rng_including_unchanged_embedding(upstream):
    base = TinyFullModel()
    pristine = copy.deepcopy(base)
    source = convert_lora(base, package())
    source_original = copy.deepcopy(source)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        expected = {}
        for name, ref in base.named_parameters():
            current = dict(source.named_parameters())[name]
            delta = current - ref
            mask = torch.bernoulli(torch.full_like(delta, .5))
            expected[name] = ref + delta * (1 - mask) / .5
    result, audit = single_full_model(base, source, .5, upstream_path=upstream, mask_seed=7)
    assert result is source
    assert parameter_manifest(base) == parameter_manifest(pristine)
    assert any(not torch.equal(value, dict(source_original.named_parameters())[name])
               for name, value in result.named_parameters())
    assert all(torch.equal(value, expected[name]) for name, value in result.named_parameters())
    assert audit['official_entrypoint'].startswith('mask_model_weights')


def test_single_model_p0_preserves_full_source(upstream):
    base = TinyFullModel()
    source = convert_lora(base, package())
    before = parameter_manifest(source)
    result, _ = single_full_model(base, source, 0, upstream_path=upstream)
    assert parameter_manifest(result) == before


def test_full_model_nonzero_merge_is_identical_to_direct_author_call(upstream):
    base = TinyFullModel()
    sources = [convert_lora(base, package(x)) for x in (.125, .25, .375)]
    direct_base, direct_sources = copy.deepcopy(base), copy.deepcopy(sources)
    method_class, _ = _load_official(upstream, OFFICIAL_COMMIT)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(0)
        direct = method_class('mask_merging').get_merged_model(
            merged_model=direct_base, models_to_merge=direct_sources,
            exclude_param_names_regex=[], weight_format='delta_weight',
            weight_mask_rates=[.2] * 3, use_weight_rescale=True, mask_strategy='random',
            mask_apply_method='average_merging', models_use_deepcopy=False)
    result, audit = merge_full_models(base, sources, .2, upstream_path=upstream)
    assert parameter_manifest(result) == parameter_manifest(direct)
    assert [parameter_manifest(s) for s in sources] == [parameter_manifest(s) for s in direct_sources]
    assert audit['source_count'] == 3 and audit['drop_rate'] == .2


def test_absolute_overlay_roundtrip_preserves_forward_and_tied_weights(tmp_path):
    base = TinyFullModel()
    source = convert_lora(base, package())
    path = tmp_path / 'model.pt'
    record = save_full_overlay(source, base, path, {'seed': 13}, disk_margin_bytes=0)
    assert record['changed_parameter_names'] == ['q_proj.weight']
    assert record['metadata'] == {'seed': 13}
    assert record['full_parameter_sha256'] == parameter_manifest_sha256(parameter_manifest(source))
    stored = torch.load(path, weights_only=True)
    assert torch.equal(stored['absolute_weights']['q_proj.weight'], source.q_proj.weight)
    loaded = load_full_overlay(base, path)
    assert type(loaded) is TinyFullModel and loaded.head.weight is loaded.embedding.weight
    assert parameter_manifest(loaded) == parameter_manifest(source)
    assert torch.equal(loaded(torch.tensor([1, 2])), source(torch.tensor([1, 2])))
    assert not torch.equal(base.q_proj.weight, source.q_proj.weight)


def test_overlay_rejects_wrong_base_tampering_and_budget(tmp_path):
    base = TinyFullModel()
    source = convert_lora(base, package())
    path = tmp_path / 'model.pt'
    with pytest.raises(ValueError, match='budget'):
        save_full_overlay(source, base, path, {}, max_payload_bytes=1, disk_margin_bytes=0)
    assert not path.exists()
    save_full_overlay(source, base, path, {}, disk_margin_bytes=0)
    wrong = copy.deepcopy(base)
    with torch.no_grad():
        wrong.embedding.weight.add_(1)
    with pytest.raises(ValueError, match='Wrong pristine'):
        load_full_overlay(wrong, path)
    stored = torch.load(path, weights_only=True)
    stored['absolute_weights']['q_proj.weight'][0, 0] += .5
    torch.save(stored, path)
    with pytest.raises(ValueError, match='every recorded tensor'):
        load_full_overlay(base, path)


def test_changed_tied_parameter_stored_once_and_full_names_verified(tmp_path):
    base = TinyFullModel()
    changed = copy.deepcopy(base)
    with torch.no_grad():
        changed.embedding.weight.add_(.25)
    path = tmp_path / 'tied.pt'
    record = save_full_overlay(changed, base, path, {}, disk_margin_bytes=0)
    assert record['changed_parameter_names'] == ['embedding.weight']
    assert load_full_overlay(base, path).head.weight is not base.head.weight
    assert parameter_manifest(load_full_overlay(base, path)) == parameter_manifest(changed)


def test_mismatched_structure_or_same_objects_cannot_call_author(upstream):
    base = TinyFullModel()
    with pytest.raises(ValueError, match='distinct'):
        single_full_model(base, base, .1, upstream_path=upstream)
    bad = TinyFullModel()
    bad.head.weight = nn.Parameter(bad.head.weight.detach().clone())
    with pytest.raises(ValueError, match='Tied'):
        single_full_model(base, bad, .1, upstream_path=upstream)


def test_scalar_hash_uses_same_bytes_as_flattened_tensor():
    assert tensor_sha256(torch.tensor(1.)) == tensor_sha256(torch.tensor([1.]))


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_llama_move_preserves_fp32_rope_and_matches_native_loader(tmp_path, dtype):
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    torch.manual_seed(11)
    config = LlamaConfig(vocab_size=32, hidden_size=128, intermediate_size=256,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                         max_position_embeddings=128, tie_word_embeddings=True)
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    full = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32, attn_implementation='sdpa')
    native = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=dtype, attn_implementation='sdpa').eval()
    original_freq = full.model.rotary_emb.inv_freq.clone()
    assert original_freq.shape == (32,)
    assert (original_freq != original_freq.to(torch.bfloat16).float()).sum().item() == 31
    moved = move_for_inference(full, 'cpu', dtype)
    assert moved is full
    assert moved.model.embed_tokens.weight is moved.lm_head.weight
    assert all(p.dtype == dtype for p in moved.parameters())
    assert moved.model.rotary_emb.inv_freq.dtype == torch.float32
    assert moved.model.rotary_emb.original_inv_freq is moved.model.rotary_emb.inv_freq
    assert torch.equal(moved.model.rotary_emb.inv_freq, original_freq)
    assert torch.equal(moved.model.rotary_emb.inv_freq, native.model.rotary_emb.inv_freq)
    assert parameter_manifest(moved) == parameter_manifest(native)
    ids = torch.tensor([[1, 3, 2, 17, 11, 8, 5], [1, 6, 7, 8, 9, 10, 11]])
    with torch.no_grad():
        assert torch.equal(moved(ids).logits, native(ids).logits)
