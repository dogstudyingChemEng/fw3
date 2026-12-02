# Build Note — Level 0 independent-scene LoRA

| Rung | Feature | Acceptance check | Tier | Status |
|------|---------|------------------|------|--------|
| F0 | raw text → external schema → output spine | `python -m scfc_lora.smoke_test` | MUST | ✅ |
| F1 | repository data adapters and scene schema registry | `python -m scfc_lora.validate_data` | MUST | ✅ |
| F2 | train/save/reload independent scene adapter | `python -m scfc_lora.smoke_test --train` | MUST | ✅ |
| F3 | prompt-free multi-scene routing and inference | `python -m scfc_lora.smoke_test --train --infer` | MUST | ✅ |
| F4 | HuggingFace + PEFT production path | `python -m scfc_lora.validate_hf --local-files-only` | SHOULD | ✅ |

## Run record

- F0: `python -m scfc_lora.smoke_test` — exit 0; external-schema JSON emitted.
- F1: `python -m scfc_lora.validate_data --config configs/level0_scenes.json` — exit 0; four JSONL scenes validated.
- F2: `python -m scfc_lora.smoke_test --train` — exit 0; two scene artifacts and `router.json` written.
- F3: `python -m scfc_lora.smoke_test --train --infer` — exit 0; raw-text routing, adapter reload and inference JSON written.
- F4: `python -m scfc_lora.validate_hf --model-name huawei-noah/TinyBERT_General_4L_312D --local-files-only` — exit 0; PEFT construction validated.
- Additional integration check: local TinyBERT HF training on four scenes (`limit=256`, one epoch) and reload inference — exit 0; artifacts in `artifacts/level0_hf/`.

## Deferred

- Shared low-rank dictionary, residual allocation, consolidation, replay and
  formal accuracy/cost comparison belong to later levels.

## Blockers

- External silent-assumption reviewer was unavailable because the selected model
  was at capacity; this is recorded in `SILENT_ASSUMPTION_SWEEP.json`. Local
  deterministic checks passed.
