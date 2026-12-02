"""Minimal causal-LM JSON extraction path.

This module is deliberately separate from the historical token-classification
pipeline. It trains only PEFT LoRA weights on a local causal language model;
the prompt contains a fixed instruction, the external Schema entity types,
and the raw text, while the target is a deterministic entity JSON object.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import torch

from .data import Entity, Example


class SampleTooLong(ValueError):
    """Raised when a sample would require truncating its target JSON."""


def build_prompt(text: str, entity_types: Sequence[str]) -> str:
    """Build the single Schema-conditioned prompt used by every path."""

    if not entity_types:
        raise ValueError("entity_types must not be empty")
    type_text = ", ".join(str(entity_type) for entity_type in entity_types)
    return (
        "You are an expert in named entity recognition.\n"
        f"Extract all entities from the text using only these entity types:\n{type_text}\n"
        "Copy each entity mention exactly as it appears in the text.\n"
        "Do not invent entities or entity types.\n"
        "Return only one valid JSON object in this format:\n"
        f"{{\"entities\":[{{\"text\":\"...\",\"type\":\"...\"}}]}}\n"
        "If no entities are found, return {\"entities\":[]}.\n\n"
        f"Text:\n{text}\n\n"
        "Answer:\n"
    )


def _ordered_entities(entities: Iterable[Entity]) -> List[Entity]:
    # Spans produced by the repository loader have character offsets.  Keep a
    # stable fallback for manually constructed examples without offsets.
    indexed = list(enumerate(entities))
    return [
        entity
        for _, entity in sorted(
            indexed,
            key=lambda pair: (
                pair[1].start if pair[1].start >= 0 else 10**18,
                pair[1].end if pair[1].end >= 0 else 10**18,
                pair[0],
            ),
        )
    ]


def target_object(example: Example) -> Dict[str, List[Dict[str, str]]]:
    """Return the deterministic target object for one example."""

    return {
        "entities": [
            {"text": str(entity.text), "type": str(entity.type)}
            for entity in _ordered_entities(example.entities)
        ]
    }


def build_target(example: Example) -> str:
    """Serialize the target without whitespace or key-order ambiguity."""

    return json.dumps(
        target_object(example), ensure_ascii=False, separators=(",", ":")
    )


# Short compatibility names used by the standalone unit tests and smoke
# harness.  The canonical public names above remain descriptive for callers.
build_target_json = build_target


def parse_entity_json(raw: str) -> List[Dict[str, str]]:
    """Parse the exact generated JSON object.

    No repair or extraction from surrounding prose is attempted.  Invalid JSON
    and invalid object shapes receive explicit ``ValueError`` messages.
    """

    try:
        payload = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid entity JSON: {exc.msg}") from exc
    if not isinstance(payload, dict) or set(payload) != {"entities"}:
        raise ValueError("invalid entity JSON: expected an object with only 'entities'")
    entities = payload["entities"]
    if not isinstance(entities, list):
        raise ValueError("invalid entity JSON: 'entities' must be a list")
    parsed: List[Dict[str, str]] = []
    for index, item in enumerate(entities):
        if not isinstance(item, dict) or set(item) != {"text", "type"}:
            raise ValueError(
                f"invalid entity JSON: entity {index} must contain only 'text' and 'type'"
            )
        if not isinstance(item["text"], str) or not isinstance(item["type"], str):
            raise ValueError(f"invalid entity JSON: entity {index} values must be strings")
        parsed.append({"text": item["text"], "type": item["type"]})
    return parsed


parse_entities_json = parse_entity_json


def build_sequence(
    prompt_ids: Sequence[int], target_ids: Sequence[int], eos_token_id: int
) -> tuple[List[int], List[int]]:
    """Create concatenated ids and causal labels for unit-level callers."""

    output_ids = [int(value) for value in target_ids]
    if not output_ids or output_ids[-1] != int(eos_token_id):
        output_ids.append(int(eos_token_id))
    prompt = [int(value) for value in prompt_ids]
    return prompt + output_ids, [-100] * len(prompt) + output_ids


def _token_ids(tokenizer: Any, text: str) -> List[int]:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(value) for value in ids]


def build_features(
    example: Example,
    tokenizer: Any,
    entity_types: Sequence[str],
    max_length: Optional[int] = None,
) -> Dict[str, List[int]]:
    """Build causal-LM inputs and masked labels for one example.

    The prompt labels are all ``-100``.  The JSON target and the required EOS
    token are the only positions contributing to next-token loss.
    """

    prompt_ids = _token_ids(tokenizer, build_prompt(example.text, entity_types))
    target_ids = _token_ids(tokenizer, build_target(example))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("tokenizer must define eos_token_id")
    if not target_ids or target_ids[-1] != int(eos_id):
        target_ids.append(int(eos_id))
    total = len(prompt_ids) + len(target_ids)
    if max_length is not None and total > max_length:
        raise SampleTooLong(
            f"sample has {total} tokens, exceeding max_length={max_length}; "
            "target JSON was not truncated"
        )
    input_ids = prompt_ids + target_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + target_ids,
        "prompt_length": len(prompt_ids),
        "target_length": len(target_ids),
    }


def collate_features(features: Sequence[Mapping[str, Sequence[int]]], pad_token_id: int) -> Dict[str, torch.Tensor]:
    """Right-pad feature rows for a causal-LM training batch."""

    if not features:
        raise ValueError("cannot collate an empty batch")
    width = max(len(row["input_ids"]) for row in features)
    input_rows, mask_rows, label_rows = [], [], []
    for row in features:
        length = len(row["input_ids"])
        input_rows.append(list(row["input_ids"]) + [pad_token_id] * (width - length))
        mask_rows.append(list(row["attention_mask"]) + [0] * (width - length))
        label_rows.append(list(row["labels"]) + [-100] * (width - length))
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
    }


@dataclass
class GenerativeArtifact:
    model_name: str
    adapter_dir: str
    train_examples: int
    skipped_too_long: int
    max_length: Optional[int]
    epochs: int
    seed: int


class GenerativeLoRAExtractor:
    """Small wrapper for train/save/reload/generate with a causal LLaMA."""

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        torch_dtype: Optional[str] = None,
        local_files_only: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
    ):
        self.model_name = model_name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.torch_dtype = torch_dtype
        self.local_files_only = local_files_only
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.model = None
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

    def _load_base(self):
        from transformers import AutoModelForCausalLM

        kwargs: Dict[str, Any] = {"local_files_only": self.local_files_only}
        if self.torch_dtype and self.torch_dtype != "auto":
            kwargs["torch_dtype"] = getattr(torch, self.torch_dtype)
        elif self.torch_dtype == "auto":
            kwargs["torch_dtype"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        return model.to(self.device)

    def _attach_lora(self, base_model: Any):
        from peft import LoraConfig, TaskType, get_peft_model

        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        model = get_peft_model(base_model, config)
        for name, parameter in model.named_parameters():
            parameter.requires_grad = "lora_" in name
        # Keep the language-model head frozen even if a future PEFT default
        # changes.  The adapter itself remains the only trainable component.
        for name, parameter in model.named_parameters():
            if "lm_head" in name:
                parameter.requires_grad = False
        return model

    def new_model(self):
        return self._attach_lora(self._load_base())

    def load_adapter(self, adapter_dir: str | Path):
        from peft import PeftModel

        base = self._load_base()
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
        model.to(self.device).eval()
        return model

    def train(
        self,
        examples: Sequence[Example],
        output_dir: str | Path,
        entity_types: Sequence[str],
        epochs: int = 1,
        batch_size: int = 1,
        lr: float = 2e-4,
        max_length: Optional[int] = 512,
        seed: int = 13,
    ) -> GenerativeArtifact:
        if not examples:
            raise ValueError("no training examples")
        random.seed(seed)
        torch.manual_seed(seed)
        model = self.new_model()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise RuntimeError("no trainable LoRA parameters found")
        optimizer = torch.optim.AdamW(trainable, lr=lr)
        features: List[Dict[str, List[int]]] = []
        skipped = 0
        for example in examples:
            try:
                features.append(build_features(example, self.tokenizer, entity_types, max_length=max_length))
            except SampleTooLong:
                skipped += 1
        if not features:
            raise ValueError("all training examples exceed max_length")
        model.train()
        for _ in range(epochs):
            order = list(range(len(features)))
            random.shuffle(order)
            for begin in range(0, len(order), batch_size):
                rows = [features[index] for index in order[begin : begin + batch_size]]
                batch = {
                    key: value.to(self.device)
                    for key, value in collate_features(rows, self.tokenizer.pad_token_id).items()
                }
                optimizer.zero_grad(set_to_none=True)
                loss = model(**batch).loss
                loss.backward()
                optimizer.step()
        model.eval()
        self.model = model
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)
        artifact = GenerativeArtifact(
            model_name=self.model_name,
            adapter_dir=str(output_path),
            train_examples=len(features),
            skipped_too_long=skipped,
            max_length=max_length,
            epochs=epochs,
            seed=seed,
        )
        (output_path / "smoke_artifact.json").write_text(
            json.dumps(asdict(artifact), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return artifact

    def train_features(
        self,
        features: Sequence[Mapping[str, Sequence[int]]],
        output_dir: str | Path,
        *,
        epochs: int = 1,
        batch_size: int = 1,
        lr: float = 2e-4,
        seed: int = 13,
        grad_accum_steps: int = 1,
        log_path: str | Path | None = None,
        progress_interval: int = 100,
    ) -> Dict[str, Any]:
        """Train on length-checked features and record every optimizer step."""

        if not features:
            raise ValueError("no training features")
        if epochs < 1 or batch_size < 1 or grad_accum_steps < 1:
            raise ValueError("epochs, batch_size and grad_accum_steps must be positive")
        random.seed(seed)
        torch.manual_seed(seed)
        model = self.new_model()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise RuntimeError("no trainable LoRA parameters found")
        trainable_count = sum(parameter.numel() for parameter in trainable)
        total_count = sum(parameter.numel() for parameter in model.parameters())
        optimizer = torch.optim.AdamW(trainable, lr=lr)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        log_handle = Path(log_path).open("w", encoding="utf-8") if log_path else None
        start_time = time.perf_counter()
        micro_steps = 0
        optimizer_steps = 0
        loss_sum = 0.0
        loss_count = 0
        epoch_summaries = []
        try:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for epoch in range(1, epochs + 1):
                order = list(range(len(features)))
                random.shuffle(order)
                epoch_loss_sum = 0.0
                epoch_loss_count = 0
                pending_micro = 0
                for begin in range(0, len(order), batch_size):
                    rows = [features[index] for index in order[begin : begin + batch_size]]
                    batch = {
                        key: value.to(self.device)
                        for key, value in collate_features(rows, self.tokenizer.pad_token_id).items()
                    }
                    loss = model(**batch).loss
                    loss_value = float(loss.detach().cpu())
                    loss_sum += loss_value
                    loss_count += 1
                    epoch_loss_sum += loss_value
                    epoch_loss_count += 1
                    (loss / grad_accum_steps).backward()
                    micro_steps += 1
                    pending_micro += 1
                    is_last_batch = begin + batch_size >= len(order)
                    if pending_micro >= grad_accum_steps or is_last_batch:
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        optimizer_steps += 1
                        step_record = {
                            "epoch": epoch,
                            "optimizer_step": optimizer_steps,
                            "micro_step": micro_steps,
                            "loss": loss_value,
                            "examples_seen_in_epoch": min(begin + batch_size, len(order)),
                        }
                        if log_handle:
                            log_handle.write(json.dumps(step_record, ensure_ascii=False) + "\n")
                            log_handle.flush()
                        if progress_interval and optimizer_steps % progress_interval == 0:
                            print(json.dumps(step_record, ensure_ascii=False), flush=True)
                        pending_micro = 0
                epoch_summaries.append(
                    {
                        "epoch": epoch,
                        "mean_loss": epoch_loss_sum / max(1, epoch_loss_count),
                        "micro_steps": epoch_loss_count,
                    }
                )
            model.eval()
            self.model = model
            model.save_pretrained(output_path)
            self.tokenizer.save_pretrained(output_path)
        finally:
            if log_handle:
                log_handle.close()
        elapsed = time.perf_counter() - start_time
        return {
            "train_examples": len(features),
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "learning_rate": lr,
            "seed": seed,
            "micro_steps": micro_steps,
            "optimizer_steps": optimizer_steps,
            "mean_train_loss": loss_sum / max(1, loss_count),
            "epoch_summaries": epoch_summaries,
            "trainable_parameter_count": trainable_count,
            "total_parameter_count": total_count,
            "elapsed_seconds": elapsed,
            "adapter_dir": str(output_path),
        }

    def generate_text(
        self,
        model: Any,
        text: str,
        entity_types: Sequence[str],
        max_new_tokens: int = 128,
    ) -> str:
        prompt_ids = _token_ids(self.tokenizer, build_prompt(text, entity_types))
        inputs = {
            "input_ids": torch.tensor([prompt_ids], dtype=torch.long, device=self.device),
            "attention_mask": torch.ones((1, len(prompt_ids)), dtype=torch.long, device=self.device),
        }
        model.eval()
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )[0]
        new_tokens = generated[len(prompt_ids) :]
        # Special EOS/control tokens are not part of the JSON text.  The raw
        # generated JSON content is kept verbatim, without repair or parsing.
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def generate_batch_texts(
        self,
        model: Any,
        texts: Sequence[str],
        entity_types: Sequence[str],
        max_new_tokens: int = 128,
    ) -> List[Dict[str, Any]]:
        """Generate deterministic continuations with length-limit metadata."""

        if not texts:
            return []
        old_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            encoded = self.tokenizer(
                [build_prompt(text, entity_types) for text in texts],
                add_special_tokens=False,
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            inputs = {key: value.to(self.device) for key, value in encoded.items()}
            model.eval()
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            prompt_width = inputs["input_ids"].shape[1]
            results = []
            for row in generated[:, prompt_width:]:
                token_ids = row.detach().cpu().tolist()
                end = len(token_ids)
                if self.tokenizer.eos_token_id in token_ids:
                    end = token_ids.index(self.tokenizer.eos_token_id) + 1
                used = token_ids[:end]
                results.append(
                    {
                        "raw_text": self.tokenizer.decode(used, skip_special_tokens=True),
                        "generated_tokens": len(used),
                        "hit_max_new_tokens": len(used) >= max_new_tokens,
                    }
                )
            return results
        finally:
            self.tokenizer.padding_side = old_padding_side

