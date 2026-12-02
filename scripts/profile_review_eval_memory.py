"""Engineering-only allocator cap witness on old validation predictions."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch  # noqa:E402
from scfc_lora.review_supplement.common import read,scene_data  # noqa:E402
from scfc_lora.supplement.runtime import build_model,clear_slots,evaluate,file_hash,atomic_json,require_frozen  # noqa:E402
from scfc_lora.supplement.packages import install_lora,load_package  # noqa:E402

root=Path('artifacts/review_supplement_20261202_v1').resolve()
require_frozen(root)
cfg=read(root/'protocol.json')
torch.cuda.init()
cap=12032*2**20
torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory,0)
model=build_model(cfg['model_path'])
records={}
for dataset,scene in [('crossner','ai'),('fewnerd','source')]:
 clear_slots(model)
 torch.cuda.empty_cache()
 old=Path(cfg['old_campaign'])/dataset/'seed_13'/scene/'i8'
 path=old/'deploy.pt'
 install_lora(model,'adapter',load_package(path))
 scenes=scene_data(cfg,dataset)
 out=root/'preflight_memory_cap'/dataset
 metrics=evaluate(model,scenes[scene]['val'],scenes[scene]['types'],out,
   batch_size=256,max_length=384,max_new_tokens=160,
   identity={'scope':'allocator_memory_engineering_old_val','dataset':dataset,'scene':scene,
     'cap_bytes':cap,'files':{str(path):file_hash(path)}})
 newrows=[json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
 oldrows=[json.loads(s) for s in (old/'val/predictions.jsonl').read_text().splitlines()]
 assert len(newrows)==len(oldrows)
 keys=[k for k in oldrows[0] if 'token' in k or 'generation' in k]
 comparisons={k:sum(a[k]!=b[k] for a,b in zip(newrows,oldrows)) for k in keys}
 if not any('generated' in k and 'token' in k for k in keys):
  raise ValueError(f'Token identity field missing: {keys}')
 records[dataset]={'metrics':metrics,'differences':comparisons,'old_prediction_sha256':file_hash(old/'val/predictions.jsonl')}
 print(dataset,comparisons,flush=True)
atomic_json(root/'preflight_memory_cap/summary.json',{'status':'complete','cap_bytes':cap,
 'scope':'engineering-only old validation repeated; no scientific selection','records':records,
 'passed':all(all(v==0 for v in r['differences'].values()) for r in records.values())})
