# Level 0 Implementation Specification

**Target.** Establish a runnable independent-scene LoRA baseline for the
multi-scene extraction project.

**Inputs.** A scene's raw-text training examples, an external JSON Schema
registry entry, and a local HuggingFace checkpoint (or the deterministic hash
encoder used only for offline smoke tests). The legacy dataset `prompt` and
`target` fields are ignored.

**Outputs.** One scene artifact containing trainable adapter/head parameters and
an external scene prototype; a router artifact containing scene prototypes;
inference JSON selected from raw text, with entities formatted by the selected
external Schema.

**Success command.** `python -m scfc_lora.smoke_test` exits zero and writes
`artifacts/level0_smoke/router.json`.

**Base commit.** No usable Git repository is present in this workspace.

**Scope cuts.** No shared dictionary, residual allocation, consolidation,
replay, formal comparison, or paper claims. The router is prototype-based and
prompt-free; an oracle scene ID remains available to callers through the model
artifact interface for debugging.
