"""Shared training loop for composed multi-slot methods.

The frozen protocol (epochs, patience, best_raw / best_significant, completion
loss, checkpoint per epoch, full seen-dev evaluation per epoch) is identical to
the independent baseline.  The only difference is the score used for model
selection: shared methods use the macro average over seen-scene dev sets and
micro F1 as the tie-breaker.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from .lora_composition import ComposedLM, collate_composed


@dataclass(frozen=True)
class TrainConfig:
    min_epochs: int = 3
    max_epochs: int = 8
    patience: int = 2
    min_delta: float = 0.0005
    learning_rate: float = 2e-4
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    seed: int = 13


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


GateBuilder = Callable[[Sequence[str], int, torch.device], dict[str, torch.Tensor | float]]
EvalFn = Callable[[int], dict[str, Any]]


def _raw_better(macro: float, micro: float, best_macro: float, best_micro: float) -> bool:
    if macro > best_macro + 1e-15:
        return True
    return abs(macro - best_macro) <= 1e-15 and micro > best_micro + 1e-15


def train_composed(
    composed: ComposedLM,
    features: Sequence[Mapping[str, Any]],
    trainable_slots: Sequence[str],
    gate_builder: GateBuilder,
    eval_fn: EvalFn,
    config: TrainConfig,
    output_dir: Path,
    *,
    phase_name: str = "train",
    progress_every_steps: int = 50,
    initial_state: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    if not features:
        raise ValueError("no training features")
    if initial_state is not None:
        composed.restore_state(initial_state)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed)
    composed.set_trainable(list(trainable_slots))
    params = composed.parameters_for(list(trainable_slots), trainable_only=True)
    if not params:
        raise RuntimeError(f"no trainable parameters for slots {trainable_slots}")
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate)
    log = (output_dir / f"{phase_name}.train.log").open("w", encoding="utf-8")
    epoch_rows: list[dict[str, Any]] = []
    best_raw = float("-inf")
    best_raw_micro = float("-inf")
    best_sig = float("-inf")
    patience_left = config.patience
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_summary: dict[str, Any] | None = None
    step = 0
    start = time.perf_counter()
    last_epoch = 0
    try:
        for epoch in range(1, config.max_epochs + 1):
            last_epoch = epoch
            composed.model.train()
            order = list(range(len(features)))
            random.shuffle(order)
            losses: list[float] = []
            epoch_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            for begin in range(0, len(order), config.batch_size):
                rows = [features[index] for index in order[begin : begin + config.batch_size]]
                batch, scenes = collate_composed(rows, composed.tokenizer.pad_token_id)
                batch = {key: value.to(composed.device) for key, value in batch.items()}
                gates = gate_builder(scenes, len(scenes), composed.device)
                composed.clear_gates()
                for slot_name, value in gates.items():
                    composed.set_gate(slot_name, value)
                loss = composed.model(**batch).loss
                losses.append(float(loss.detach().cpu()))
                (loss / config.gradient_accumulation_steps).backward()
                step += 1
                if (
                    (begin // config.batch_size + 1) % config.gradient_accumulation_steps == 0
                    or begin + config.batch_size >= len(order)
                ):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if progress_every_steps and step % progress_every_steps == 0:
                    record = {"epoch": epoch, "step": step, "loss": losses[-1], "phase": phase_name}
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(json.dumps(record), flush=True)
            checkpoint = output_dir / f"{phase_name}_checkpoint-epoch{epoch}"
            composed.save_state(checkpoint / "state.pt")
            composed.model.eval()
            summary = eval_fn(epoch)
            macro = float(summary.get("macro_span_f1", 0.0))
            micro = float(summary.get("micro_span", {}).get("f1", 0.0))
            raw_improved = _raw_better(macro, micro, best_raw, best_raw_micro)
            sig_improved = macro > best_sig + config.min_delta
            if raw_improved:
                best_raw = macro
                best_raw_micro = micro
                best_epoch = epoch
                best_state = composed.clone_state()
                best_summary = summary
                composed.save_state(output_dir / f"{phase_name}_best_state.pt")
            if sig_improved:
                best_sig = macro
                patience_left = config.patience
            elif epoch >= config.min_epochs:
                patience_left -= 1
            record = {
                "epoch": epoch,
                "phase": phase_name,
                "mean_loss": sum(losses) / max(len(losses), 1),
                "dev_macro_span_f1": macro,
                "dev_micro_span_f1": micro,
                "best_raw_macro": best_raw,
                "best_raw_epoch": best_epoch,
                "best_significant_macro": best_sig,
                "patience_left": patience_left,
                "epoch_seconds": time.perf_counter() - epoch_start,
                "dev_prediction_paths": summary.get("prediction_paths", {}),
            }
            epoch_rows.append(record)
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            if epoch >= config.min_epochs and patience_left <= 0:
                break
    finally:
        log.close()
    if best_state is None:
        best_state = composed.clone_state()
        best_epoch = last_epoch
        composed.save_state(output_dir / f"{phase_name}_best_state.pt")
    composed.restore_state(best_state)
    metrics = {
        "phase": phase_name,
        "epochs_run": len(epoch_rows),
        "best_epoch": best_epoch,
        "best_raw_macro": best_raw,
        "best_raw_micro": best_raw_micro,
        "mean_train_loss": sum(row["mean_loss"] for row in epoch_rows) / max(len(epoch_rows), 1),
        "elapsed_seconds": time.perf_counter() - start,
        "optimizer_steps": step,
        "trainable_parameter_count": sum(p.numel() for p in composed.model.parameters() if p.requires_grad),
        "epoch_rows": epoch_rows,
        "trainable_slots": list(trainable_slots),
        "best_state_path": str(output_dir / f"{phase_name}_best_state.pt"),
        "best_dev_summary": best_summary,
    }
    return metrics
