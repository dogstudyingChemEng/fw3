# Assumption Ledger — Level 0 independent-scene LoRA

ASK mode: `never` (proceed with explicit defaults and record them here).

| ID | Under-determined by the request | Chosen | Class | Source |
|----|--------------------------------|--------|-------|--------|
| A-001 | Canonical input annotation format | Accept repository JSONL `text/entities` and token JSON adapters; normalize to raw text plus character spans. Ignore legacy `prompt` and `target`. | interface | default |
| A-002 | Base encoder and LoRA target modules | HuggingFace `AutoModel` with PEFT LoRA on `query` and `value`; expose a deterministic hash encoder only for offline smoke tests. | interface | default |
| A-003 | Scene-specific output head | Give every scene its own BIO token head because schemas have different entity types. | semantic | default |
| A-004 | Prompt-free routing mechanism | Use frozen base-encoder text prototypes and cosine similarity. The router receives raw text only; Schema is read after routing. | semantic | default |
| A-005 | Prototype construction data | Mean frozen-encoder representation over that scene's training texts. | semantic | default |
| A-006 | External Schema contract | A JSON registry maps `scene_id` to entity types and output key; the model never receives this JSON as prompt text. | interface | user requirement + default |
| A-007 | Artifact persistence | Save trainable LoRA/head tensors per scene plus a router prototype; reload the frozen base from `model_name`. | interface | default |
| A-008 | Level 0 validation | Run a deterministic hash-backend smoke test only; do not run the paper comparison campaign. | semantic | user requirement |

## Notes

- A-002 keeps a real PEFT path for later experiments while making the initial
  data/route/schema flow runnable without network access.
- A-003 means Level 0 measures the complete independent-scene baseline. It does
  not claim that heads can already be shared.
