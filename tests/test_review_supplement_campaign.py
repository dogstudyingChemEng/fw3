from pathlib import Path

import pytest

from scfc_lora.review_supplement.campaign import select_dare, verify_hashes, export_storage
from scfc_lora.review_supplement.common import write_once
from scfc_lora.review_supplement.dare import dare_config_id
from scfc_lora.supplement.packages import save_package
from scfc_lora.supplement.runtime import file_hash
from scripts.dispatch_review_supplement import build_jobs
import torch


def test_dare_selection_uses_entity_score_then_registered_ties():
    specs = [{'drop_rate': p, 'lambda_value': lam, 'rank': r}
             for p in (.1, .3) for lam in (.5, 1) for r in (16, 18)]
    scores = {dare_config_id(**s): .4 for s in specs}
    assert select_dare(scores, specs, 16)['config'] == {'drop_rate': .1, 'lambda_value': .5, 'rank': 16}
    winner = {'drop_rate': .3, 'lambda_value': 1, 'rank': 16}
    scores[dare_config_id(**winner)] = .5
    assert select_dare(scores, specs, 16)['config'] == winner
    del scores[dare_config_id(**winner)]
    with pytest.raises(KeyError):
        select_dare(scores, specs, 16)


def test_registered_dag_complete_and_no_optional_extensions(tmp_path):
    cfg = {'stage_peak_mib': {'rank-train': 12000}, 'crossner_seeds': [13,42,123],
           'fewnerd_seeds': [13,42,123,2026,3407], 'rank_sweep': {'crossner': [2,4,5], 'fewnerd': [2,4]}}
    jobs = build_jobs(tmp_path, cfg)
    assert len(jobs) == 55
    assert sum(j['stage'] == 'rank-train' for j in jobs) == 19
    assert sum(j['stage'] == 'rank-test' for j in jobs) == 19
    assert sum(j['stage'] == 'gap-test' for j in jobs) == 5
    assert not any(j['name'].startswith(('X','x')) for j in jobs)
    names = {j['name'] for j in jobs}
    assert len(names) == len(jobs)
    assert all(set(j['dependencies']) <= names for j in jobs)
    freeze = next(j for j in jobs if j['name'] == 'dare_freeze')
    assert set(freeze['dependencies']) == {'dare_dev_s13','dare_dev_s42','dare_dev_s123'}


def test_immutable_config_and_changed_input_rejected(tmp_path):
    path = tmp_path / 'f.json'
    write_once(path, {'x':1})
    write_once(path, {'x':1})
    with pytest.raises(ValueError):
        write_once(path, {'x':2})
    assert verify_hashes({str(path):file_hash(path)}) == 1
    with pytest.raises(ValueError):
        verify_hashes({str(path):'wrong'})


def test_counterfactual_actual_package_count_once_and_no_compression_zero(tmp_path):
    old, new = tmp_path/'old', tmp_path/'new'
    package = {'format_version': 1, 'kind':'lora','modules': {'m': {'A':torch.ones(2,3,dtype=torch.bfloat16),
               'B':torch.ones(4,2,dtype=torch.bfloat16),'scale':1.0}},'metadata':{}}
    for scene in ('a','b'):
        save_package(package,old/'crossner'/'seed_13'/scene/'i8'/'deploy.pt')
    choices = {'a':'i8','b':'i8'}
    decisions = {'datasets':{'crossner':{'schema_types':{'a':['t'],'b':['t']},
        'seeds':{'13':{'policies':{'J':{'choices':choices}}}}}}}
    records = export_storage(new, {'old_campaign':str(old)}, decisions)
    result = records['crossner']['13']['J']
    assert result['package_savings'] == 0
    assert result['payload_savings'] == 0
    assert result['payload_bytes'] == 2*(2*3+4*2)*2
    assert Path(result['manifest_path']).exists()
