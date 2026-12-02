"""Phase-3 Sequential Shared and D002 streaming baselines with chunked loss."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from scfc_lora.evaluation_engine import aggregate_metrics, evaluate_examples
from scfc_lora.generative import SampleTooLong, collate_features
from scfc_lora.generative_span import build_span_features
from scfc_lora.lora_composition import ComposedLM, collate_composed
from scfc_lora.shared_baseline import attach_scene

from .evaluate import load_scene_examples, scene_types
from .lora_io import write_delta_adapter
from .paths import BASE_MODEL, ORDER, SCENES, append_run_event, ensure_empty, write_json
from .state import SystemState
from .train import LOSS_CHUNK, chunked_completion_loss


@dataclass(frozen=True)
class SharedTrainConfig:
    min_epochs: int = 3
    max_epochs: int = 8
    patience: int = 2
    min_delta: float = 0.0005
    learning_rate: float = 2e-4
    batch_size: int = 8
    eval_batch_size: int = 32
    seed: int = 13
    micro_batch_size: int = 8


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_scene_features(scene: str, tokenizer: Any) -> list[dict[str, Any]]:
    examples = load_scene_examples(scene, "train")
    features: list[dict[str, Any]] = []
    for example in examples:
        try:
            features.append(build_span_features(example, tokenizer, SCENES[scene]["max_length"]))
        except SampleTooLong as exc:
            raise RuntimeError(f"v2 baseline forbids train skips: {scene}: {exc}") from exc
    return attach_scene(features, scene)


def _evaluate_seen(
    composed: ComposedLM,
    seen: Sequence[str],
    state_slots: Mapping[str, Sequence[str]],
    output_dir: Path,
    epoch: int,
    batch_size: int,
) -> dict[str, Any]:
    per_scene = {}
    for scene in seen:
        examples = load_scene_examples(scene, "dev")
        metrics = evaluate_examples(
            composed,
            examples,
            state_slots[scene],
            scene_types(scene),
            SCENES[scene]["max_new_tokens"],
            batch_size,
            output_dir / f"dev_epoch{epoch}_{scene}.jsonl",
            "dev",
            group_id=scene,
            progress_every_batches=0,
        )
        per_scene[scene] = metrics
    summary = aggregate_metrics(per_scene)
    summary["epoch"] = epoch
    return summary


def train_stage(
    composed: ComposedLM,
    features: Sequence[Mapping[str, Any]],
    trainable_slots: Sequence[str],
    gate_builder: Callable[[Sequence[str], int, torch.device], dict[str, torch.Tensor | float]],
    eval_fn: Callable[[int], dict[str, Any]],
    config: SharedTrainConfig,
    output_dir: Path,
    *,
    initial_state: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    if initial_state is not None:
        composed.restore_state(initial_state)
    output_dir.mkdir(parents=True, exist_ok=True)
    _set_seed(config.seed)
    composed.set_trainable(list(trainable_slots))
    params = composed.parameters_for(list(trainable_slots), trainable_only=True)
    if not params:
        raise RuntimeError(f"no trainable parameters for {trainable_slots}")
    composed.model.train()
    composed.model.config.use_cache = False
    composed.model.model.gradient_checkpointing_enable()
    if hasattr(composed.model, "enable_input_require_grads"):
        composed.model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate)
    log = (output_dir / "train.log").open("w", encoding="utf-8")
    rows: list[dict[str, Any]] = []
    best_macro = float("-inf")
    best_micro = float("-inf")
    best_sig = float("-inf")
    patience = config.patience
    best_state = None
    best_summary = None
    best_epoch = 0
    started = time.perf_counter()
    try:
        for epoch in range(1, config.max_epochs + 1):
            composed.model.train()
            order = list(range(len(features)))
            random.shuffle(order)
            losses = []
            optimizer.zero_grad(set_to_none=True)
            for begin in range(0, len(order), config.batch_size):
                batch_rows = [features[index] for index in order[begin : begin + config.batch_size]]
                micro = max(1, min(int(config.micro_batch_size), len(batch_rows)))
                if micro >= len(batch_rows):
                    batch, scenes = collate_composed(batch_rows, composed.tokenizer.pad_token_id)
                    batch = {key: value.to(composed.device) for key, value in batch.items()}
                    gates = gate_builder(scenes, len(scenes), composed.device)
                    composed.clear_gates()
                    for name, value in gates.items():
                        composed.set_gate(name, value)
                    loss = chunked_completion_loss(
                        composed.model, batch["input_ids"], batch["attention_mask"], batch["labels"],
                        chunk=LOSS_CHUNK,
                    )
                else:
                    weighted = None
                    total_count = torch.zeros((), device=composed.device)
                    for mbegin in range(0, len(batch_rows), micro):
                        micro_rows = batch_rows[mbegin : mbegin + micro]
                        batch, scenes = collate_composed(micro_rows, composed.tokenizer.pad_token_id)
                        batch = {key: value.to(composed.device) for key, value in batch.items()}
                        gates = gate_builder(scenes, len(scenes), composed.device)
                        composed.clear_gates()
                        for name, value in gates.items():
                            composed.set_gate(name, value)
                        micro_loss = chunked_completion_loss(
                            composed.model, batch["input_ids"], batch["attention_mask"], batch["labels"],
                            chunk=LOSS_CHUNK,
                        )
                        count = (batch["labels"] != -100).sum().to(torch.float32)
                        weighted = micro_loss * count if weighted is None else weighted + micro_loss * count
                        total_count = total_count + count
                    loss = weighted / total_count.clamp_min(1)
                losses.append(float(loss.detach().cpu()))
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            composed.model.eval()
            composed.model.config.use_cache = True
            summary = eval_fn(epoch)
            composed.model.config.use_cache = False
            macro = float(summary["macro_span_f1"])
            micro = float(summary["micro_span"]["f1"])
            raw_better = macro > best_macro + 1e-15 or (abs(macro - best_macro) <= 1e-15 and micro > best_micro + 1e-15)
            sig_better = macro > best_sig + config.min_delta
            if raw_better:
                best_macro, best_micro = macro, micro
                best_state = composed.clone_state()
                best_summary = summary
                best_epoch = epoch
                torch.save(best_state, output_dir / "best_state.pt")
            if sig_better:
                best_sig = macro
                patience = config.patience
            elif epoch >= config.min_epochs:
                patience -= 1
            record = {"epoch": epoch, "mean_loss": sum(losses) / max(len(losses), 1),
                      "macro_span_f1": macro, "micro_span_f1": micro, "patience_left": patience}
            rows.append(record)
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            if epoch >= config.min_epochs and patience <= 0:
                break
    finally:
        log.close()
    if best_state is None:
        best_state = composed.clone_state()
        best_summary = eval_fn(0)
        best_epoch = len(rows)
    composed.restore_state(best_state)
    return {
        "epochs_run": len(rows),
        "best_epoch": best_epoch,
        "best_macro_span_f1": best_macro,
        "best_micro_span_f1": best_micro,
        "best_dev_summary": best_summary,
        "elapsed_seconds": time.perf_counter() - started,
        "epoch_rows": rows,
        "trainable_slots": list(trainable_slots),
        "micro_batch_size": int(config.micro_batch_size),
        "effective_batch_size": int(config.batch_size),
    }


def _slot_bytes(composed: ComposedLM, slots: Sequence[str]) -> int:
    total = 0
    for module in composed.modules.values():
        for name in slots:
            if name not in module.slots:
                continue
            slot = module.slots[name]
            if hasattr(slot, "A"):
                total += 2 * (slot.A.numel() + slot.B.numel())
            else:
                total += 2 * (slot.U.numel() + slot.Vh.numel() + slot.c.numel())
    return total


def run_shared_stream(
    *,
    method: str,
    seed: int,
    order: str,
    output_dir: str | Path,
    run_id: str,
    micro_batch_size: int = 8,
) -> dict[str, Any]:
    if method not in {"sequential_shared", "d002"}:
        raise ValueError(method)
    output_dir = Path(output_dir)
    ensure_empty(output_dir)
    scenes = ORDER[order]
    composed = ComposedLM.from_pretrained(BASE_MODEL, device="cuda", torch_dtype="bfloat16", local_files_only=True)
    if method == "sequential_shared":
        composed.add_lora("seq_shared", r=8, alpha=16, dropout=0.05, trainable=True)
    else:
        composed.add_lora("d002_shared", r=8, alpha=16, dropout=0.05, trainable=True)
    config = SharedTrainConfig(seed=seed, micro_batch_size=micro_batch_size)
    stage_records: list[dict[str, Any]] = []
    initial_state = None
    started = time.perf_counter()
    try:
        for stage, scene in enumerate(scenes):
            seen = scenes[: stage + 1]
            if method == "sequential_shared":
                trainable = ["seq_shared"]
                state_slots = {item: ["seq_shared"] for item in seen}
                gate = lambda batch_scenes, size, device: {"seq_shared": 1.0}
            else:
                composed.add_lora(f"d002_scene_{scene}", r=8, alpha=16, dropout=0.05, trainable=True)
                trainable = ["d002_shared", f"d002_scene_{scene}"]
                state_slots = {item: ["d002_shared", f"d002_scene_{item}"] for item in seen}

                def gate(batch_scenes, size, device, seen=seen):
                    gates: dict[str, torch.Tensor | float] = {"d002_shared": 1.0}
                    for item in seen:
                        gates[f"d002_scene_{item}"] = torch.tensor(
                            [1.0 if row == item else 0.0 for row in batch_scenes], device=device
                        )
                    return gates
            features = build_scene_features(scene, composed.tokenizer)
            stage_dir = output_dir / f"stage{stage}_{scene}"

            def eval_fn(epoch, seen=seen, state_slots=state_slots, stage_dir=stage_dir):
                return _evaluate_seen(composed, seen, state_slots, stage_dir, epoch, config.eval_batch_size)

            metrics = train_stage(
                composed, features, trainable, gate, eval_fn, config, stage_dir,
                initial_state=initial_state,
            )
            initial_state = composed.clone_state()
            summary = metrics["best_dev_summary"]
            per_scene = {item: float(summary["scenes"][item]["span_multiset"]["f1"]) for item in seen}
            stage_records.append({
                "stage": stage,
                "scene": scene,
                "seen_scenes": list(seen),
                "dev_f1": per_scene,
                "macro_span_f1": float(summary["macro_span_f1"]),
                "micro_span_f1": float(summary["micro_span"]["f1"]),
                "training": metrics,
                "deployment_method_bytes": _slot_bytes(composed, [s for slots in state_slots.values() for s in slots]) if method == "sequential_shared" else _slot_bytes(composed, ["d002_shared"] + [f"d002_scene_{item}" for item in seen]),
            })
            write_json(output_dir / f"stage{stage}_{scene}_record.json", stage_records[-1])
        # Final dev evaluation of every scene.
        final_dev = _evaluate_seen(composed, scenes, {
            item: (["seq_shared"] if method == "sequential_shared" else ["d002_shared", f"d002_scene_{item}"])
            for item in scenes
        }, output_dir / "final_dev", 0, config.eval_batch_size)
        # Deployment adapters.
        deployment = output_dir / "deployment"
        if method == "sequential_shared":
            template = output_dir / "deployment" / "shared"
            composed.save_peft(template, ["seq_shared"], base_model_name=BASE_MODEL)
            method_bytes = _slot_bytes(composed, ["seq_shared"])
            deployment_files = {"shared": sum(p.stat().st_size for p in template.glob("*") if p.is_file())}
        else:
            composed.save_peft(deployment / "shared", ["d002_shared"], base_model_name=BASE_MODEL)
            deployment_files = {"shared": sum(p.stat().st_size for p in (deployment / "shared").glob("*") if p.is_file())}
            for item in scenes:
                composed.save_peft(deployment / f"scene_{item}", [f"d002_scene_{item}"], base_model_name=BASE_MODEL)
                deployment_files[item] = sum(p.stat().st_size for p in (deployment / f"scene_{item}").glob("*") if p.is_file())
            method_bytes = _slot_bytes(composed, ["d002_shared"] + [f"d002_scene_{item}" for item in scenes])
        per_scene_adapters = {}
        for item in scenes:
            slots = ["seq_shared"] if method == "sequential_shared" else ["d002_shared", f"d002_scene_{item}"]
            deltas = composed.deltas(slots)
            adapter = write_delta_adapter(
                deltas, deployment / "shared", deployment / "per_scene" / item
            )
            per_scene_adapters[item] = str(adapter)
        summary = {
            "run_id": run_id,
            "phase": 3,
            "method": method,
            "seed": seed,
            "order": order,
            "status": "complete_dev_only_no_test",
            "stages": stage_records,
            "final_dev": final_dev,
            "deployment_per_scene_adapters": per_scene_adapters,
            "cost": {
                "method_bytes": method_bytes,
                "deployment_adapter_bytes": deployment_files,
                "excluded_from_online": ["training checkpoints", "dev predictions", "logs", "audit files"],
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        write_json(output_dir / "baseline.json", summary)
        append_run_event("run_finished", run_id=run_id, phase=3, method=method,
                         status=summary["status"], output_dir=str(output_dir))
        return summary
    finally:
        del composed
        torch.cuda.empty_cache()
