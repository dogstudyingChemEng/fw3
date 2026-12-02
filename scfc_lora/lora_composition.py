"""Composable LoRA / fixed-basis adapters for the simplified and SCFC methods.

The base model is a frozen decoder-only causal LM.  Each ``q_proj`` and
``v_proj`` linear layer is wrapped by :class:`ComposedLinear`, which can hold
several named adapters ("slots"):

* ``LoRASlot``  -- trainable PEFT-style ``B A`` adapter with scale alpha/r.
* ``BasisSlot`` -- a fixed set of unit rank-1 atoms with a coefficient vector
  that may be trainable (D003) or fixed (SCFC deployment).

Slots may be gated per example.  This is what lets static joint training mix
several scenes in one batch (each example activates its own scene slot) and
what lets routed evaluation send different texts to different scene states.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn


def _module_parts(name: str) -> tuple[str, str]:
    parent, _, attr = name.rpartition(".")
    return parent, attr


class LoRASlot(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int,
        alpha: float,
        dropout: float,
        *,
        a: torch.Tensor | None = None,
        b: torch.Tensor | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        self.dropout = float(dropout)
        if a is None:
            a = torch.empty(self.r, self.in_features)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        if b is None:
            b = torch.zeros(self.out_features, self.r)
        self.A = nn.Parameter(a.float().clone().contiguous(), requires_grad=trainable)
        self.B = nn.Parameter(b.float().clone().contiguous(), requires_grad=trainable)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xd = F.dropout(x, p=self.dropout, training=self.training and self.dropout > 0)
        out = F.linear(F.linear(xd.float(), self.A.float()), self.B.float()) * self.scale
        return out.to(dtype)

    def delta(self) -> torch.Tensor:
        return (self.B.float() @ self.A.float()) * self.scale

    def parameter_bytes(self) -> int:
        return 4 * (self.A.numel() + self.B.numel())


class BasisSlot(nn.Module):
    """Fixed unit atoms ``u_k v_k^T`` with a (possibly trainable) coefficient c."""

    def __init__(
        self,
        u: torch.Tensor,
        vh: torch.Tensor,
        coefficients: torch.Tensor,
        *,
        trainable_coefficients: bool = False,
    ) -> None:
        super().__init__()
        if u.ndim != 2 or vh.ndim != 2 or u.shape[1] != vh.shape[0]:
            raise ValueError("basis atoms must be U[out,k] and Vh[k,in]")
        self.register_buffer("U", u.float().clone().contiguous())
        self.register_buffer("Vh", vh.float().clone().contiguous())
        self.c = nn.Parameter(coefficients.float().clone().contiguous(), requires_grad=trainable_coefficients)

    @property
    def k(self) -> int:
        return int(self.c.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        out = F.linear(F.linear(x.float(), self.Vh) * self.c, self.U)
        return out.to(dtype)

    def delta(self) -> torch.Tensor:
        return (self.U * self.c.view(1, -1)) @ self.Vh

    def parameter_bytes(self, include_coefficients: bool = True) -> int:
        total = 4 * (self.U.numel() + self.Vh.numel())
        if include_coefficients:
            total += 4 * self.c.numel()
        return total


class MatrixBasisSlot(nn.Module):
    """Fixed shared basis with a full coefficient matrix: ``U C Vh``."""

    def __init__(self, u: torch.Tensor, vh: torch.Tensor, c: torch.Tensor, *, trainable: bool = False) -> None:
        super().__init__()
        if u.ndim != 2 or vh.ndim != 2 or c.shape != (u.shape[1], vh.shape[0]):
            raise ValueError("MatrixBasisSlot requires U[out,k], Vh[k,in], C[k,k]")
        self.register_buffer("U", u.float().clone().contiguous())
        self.register_buffer("Vh", vh.float().clone().contiguous())
        self.C = nn.Parameter(c.float().clone().contiguous(), requires_grad=trainable)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        out = F.linear(F.linear(F.linear(x.float(), self.Vh), self.C), self.U)
        return out.to(dtype)

    def delta(self) -> torch.Tensor:
        return (self.U @ self.C) @ self.Vh

    def parameter_bytes(self, include_coefficients: bool = True) -> int:
        total = 4 * (self.U.numel() + self.Vh.numel())
        if include_coefficients:
            total += 4 * self.C.numel()
        return total


class ComposedLinear(nn.Module):
    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.base = base
        self.slots = nn.ModuleDict()
        self.gates: dict[str, torch.Tensor | float] = {}

    @property
    def in_features(self) -> int:
        return int(self.base.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        for name, slot in self.slots.items():
            gate = self.gates.get(name)
            if gate is None:
                continue
            contribution = slot(x)
            if isinstance(gate, torch.Tensor):
                y = y + gate.reshape(-1, 1, 1).to(contribution.dtype) * contribution
            else:
                if float(gate) == 0.0:
                    continue
                y = y + float(gate) * contribution
        return y


class ComposedLM:
    """Owns a frozen Llama model with composable adapters on q_proj/v_proj."""

    def __init__(self, model: nn.Module, tokenizer: Any, device: torch.device | str) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.modules: dict[str, ComposedLinear] = {}
        self._replace_linear_layers()

    def _replace_linear_layers(self, target_suffixes: Sequence[str] = ("q_proj", "v_proj")) -> None:
        for name, module in list(self.model.named_modules()):
            if name.split(".")[-1] not in target_suffixes:
                continue
            if not isinstance(module, nn.Linear):
                continue
            parent_name, attr = _module_parts(name)
            parent = self.model.get_submodule(parent_name) if parent_name else self.model
            wrapped = ComposedLinear(module)
            setattr(parent, attr, wrapped)
            self.modules[name] = wrapped

    # ----- base loading -------------------------------------------------
    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        tokenizer: Any | None = None,
        device: str = "cuda",
        torch_dtype: str | None = "bfloat16",
        local_files_only: bool = True,
    ) -> "ComposedLM":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        kwargs: dict[str, Any] = {"local_files_only": local_files_only}
        if torch_dtype is not None:
            kwargs["dtype"] = getattr(torch, torch_dtype) if isinstance(torch_dtype, str) else torch_dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.to(device)
        model.eval()
        return cls(model, tokenizer, device)

    # ----- slot management ---------------------------------------------
    def module_keys(self) -> list[str]:
        return sorted(self.modules)

    def add_lora(
        self,
        slot_name: str,
        *,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        trainable: bool = True,
        modules: Mapping[str, tuple[torch.Tensor, torch.Tensor, float]] | None = None,
    ) -> None:
        for key, module in self.modules.items():
            a = b = None
            if modules is not None and key in modules:
                a, b, _scale = modules[key]
            self._add_slot(
                key,
                slot_name,
                LoRASlot(
                    module.in_features,
                    module.out_features,
                    r,
                    alpha,
                    dropout,
                    a=a,
                    b=b,
                    trainable=trainable,
                ),
            )

    def _add_slot(self, module_key: str, slot_name: str, slot: nn.Module) -> None:
        if slot_name in self.modules[module_key].slots:
            raise ValueError(f"slot already exists: {module_key}/{slot_name}")
        slot = slot.to(self.device)
        self.modules[module_key].slots[slot_name] = slot

    def add_basis(
        self,
        slot_name: str,
        atoms: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        trainable_coefficients: bool = False,
    ) -> None:
        """Add one fixed basis slot to every adapted module.

        ``atoms`` maps module key -> (U[out,k], Vh[k,in], coefficients[k]).
        Modules absent from ``atoms`` receive a zero-atom slot with k=1 so that
        coefficient vectors have a consistent shape for state serialization.
        """
        for key, module in self.modules.items():
            if key in atoms:
                u, vh, c = atoms[key]
                if u.numel() == 0:
                    k = 1
                    u = torch.zeros(module.out_features, k)
                    vh = torch.zeros(k, module.in_features)
                    c = torch.zeros(k)
            else:
                k = 1
                u = torch.zeros(module.out_features, k)
                vh = torch.zeros(k, module.in_features)
                c = torch.zeros(k)
            self._add_slot(
                key,
                slot_name,
                BasisSlot(u, vh, c, trainable_coefficients=trainable_coefficients),
            )

    def add_matrix_basis(
        self,
        slot_name: str,
        atoms: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        trainable: bool = False,
    ) -> None:
        for key, module in self.modules.items():
            if key not in atoms:
                raise KeyError(f"missing matrix basis for {key}")
            u, vh, c = atoms[key]
            self._add_slot(key, slot_name, MatrixBasisSlot(u, vh, c, trainable=trainable))

    def add_exact_delta(
        self,
        slot_name: str,
        deltas: Mapping[str, torch.Tensor],
        *,
        max_rank: int = 64,
        relative_threshold: float = 1e-6,
    ) -> None:
        """Represent a (possibly summed) delta exactly in unit rank-1 atoms."""
        for key, module in self.modules.items():
            if key not in deltas:
                raise KeyError(f"missing delta for {key}")
            u, s, vh = torch.linalg.svd(deltas[key].float().to(self.device), full_matrices=False)
            cutoff = max(1e-8, relative_threshold * float(s[0].item()) if s.numel() else 1e-8)
            keep = int((s > cutoff).sum().item())
            keep = min(keep, max_rank)
            u, vh, s = u.cpu(), vh.cpu(), s.cpu()
            self._add_slot(
                key,
                slot_name,
                BasisSlot(u[:, :keep], vh[:keep, :], s[:keep], trainable_coefficients=False),
            )

    def set_gate(self, slot_name: str, value: torch.Tensor | float | None) -> None:
        for module in self.modules.values():
            if slot_name in module.slots:
                if value is None:
                    module.gates.pop(slot_name, None)
                else:
                    module.gates[slot_name] = value

    def set_module_gate(self, module_key: str, slot_name: str, value: torch.Tensor | float | None) -> None:
        module = self.modules[module_key]
        if slot_name not in module.slots:
            raise KeyError(f"unknown slot {slot_name} on {module_key}")
        if value is None:
            module.gates.pop(slot_name, None)
        else:
            module.gates[slot_name] = value

    def clear_gates(self) -> None:
        for module in self.modules.values():
            module.gates = {}

    def remove_slot(self, slot_name: str) -> None:
        for module in self.modules.values():
            if slot_name in module.slots:
                del module.slots[slot_name]
            module.gates.pop(slot_name, None)

    def set_probe(self, module_key: str, delta: torch.Tensor, rank_limit: int = 64) -> None:
        """Activate an exact low-rank probe on exactly one adapted module."""
        module = self.modules[module_key]
        if "probe" in module.slots:
            del module.slots["probe"]
        u, s, vh = torch.linalg.svd(delta.float().to(self.device), full_matrices=False)
        cutoff = max(1e-8, 1e-6 * float(s[0].item()) if s.numel() else 1e-8)
        keep = min(int((s > cutoff).sum().item()), rank_limit)
        u, vh, s = u.cpu(), vh.cpu(), s.cpu()
        if keep == 0:
            u = torch.zeros(module.out_features, 1)
            vh = torch.zeros(1, module.in_features)
            s = torch.zeros(1)
            keep = 1
        slot = BasisSlot(u[:, :keep], vh[:keep, :], s[:keep], trainable_coefficients=False)
        module.slots["probe"] = slot.to(self.device)
        self.clear_gates()
        module.gates["probe"] = 1.0

    def clear_probe(self) -> None:
        for module in self.modules.values():
            if "probe" in module.slots:
                del module.slots["probe"]
            module.gates.pop("probe", None)

    def activate(self, slot_names: Sequence[str], gate: float = 1.0) -> None:
        self.clear_gates()
        for name in slot_names:
            self.set_gate(name, gate)

    def parameters_for(self, slot_names: Sequence[str], trainable_only: bool = True) -> list[nn.Parameter]:
        selected = []
        names = set(slot_names)
        for module in self.modules.values():
            for name, slot in module.slots.items():
                if name not in names:
                    continue
                for parameter in slot.parameters():
                    if (not trainable_only) or parameter.requires_grad:
                        selected.append(parameter)
        return selected

    def set_trainable(self, slot_names: Sequence[str]) -> None:
        names = set(slot_names)
        slot_parameter_ids: set[int] = set()
        for module in self.modules.values():
            for name, slot in module.slots.items():
                for parameter in slot.parameters():
                    slot_parameter_ids.add(id(parameter))
                    parameter.requires_grad = name in names
        for parameter in self.model.parameters():
            if parameter.requires_grad and id(parameter) not in slot_parameter_ids:
                raise RuntimeError("base model parameter became trainable")

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    # ----- weight extraction / deployment ------------------------------
    def delta(self, module_key: str, slot_names: Sequence[str]) -> torch.Tensor:
        module = self.modules[module_key]
        total = None
        for name in slot_names:
            if name not in module.slots:
                raise KeyError(f"unknown slot {name} on {module_key}")
            value = module.slots[name].delta().float()
            total = value if total is None else total + value
        if total is None:
            reference = next(module.parameters(), None)
            device = reference.device if reference is not None else self.device
            total = torch.zeros(module.out_features, module.in_features, dtype=torch.float32, device=device)
        return total

    def deltas(self, slot_names: Sequence[str]) -> dict[str, torch.Tensor]:
        return {key: self.delta(key, slot_names) for key in self.modules}

    def slot_parameter_bytes(self, slot_names: Sequence[str]) -> int:
        total = 0
        names = set(slot_names)
        for module in self.modules.values():
            for name, slot in module.slots.items():
                if name in names:
                    if isinstance(slot, LoRASlot):
                        total += slot.parameter_bytes()
                    else:
                        total += slot.parameter_bytes()
        return total

    def save_peft(
        self,
        adapter_dir: str | Path,
        slot_names: Sequence[str],
        *,
        base_model_name: str,
        max_rank: int = 64,
    ) -> Path:
        """Write the current effective delta as a PEFT-compatible rank-r adapter."""
        from safetensors.torch import save_file

        output = Path(adapter_dir)
        output.mkdir(parents=True, exist_ok=True)
        state: dict[str, torch.Tensor] = {}
        max_observed_rank = 1
        for key in self.module_keys():
            delta = self.delta(key, slot_names)
            u, s, vh = torch.linalg.svd(delta.float().to(self.device), full_matrices=False)
            cutoff = max(1e-8, 1e-6 * float(s[0].item()) if s.numel() else 1e-8)
            keep = int((s > cutoff).sum().item())
            keep = min(keep, max_rank)
            if keep == 0:
                continue
            a = vh[:keep, :].contiguous()
            b = (u[:, :keep] * s[:keep].unsqueeze(0)).contiguous()
            state[f"base_model.model.{key}.lora_A.weight"] = a.detach().cpu().half()
            state[f"base_model.model.{key}.lora_B.weight"] = b.detach().cpu().half()
            max_observed_rank = max(max_observed_rank, keep)
        save_file(state, str(output / "adapter_model.safetensors"))
        config = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": max_observed_rank,
            "lora_alpha": max_observed_rank,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
            "bias": "none",
            "base_model_name_or_path": base_model_name,
            "inference_mode": True,
        }
        (output / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        return output

    @staticmethod
    def load_peft_tensors(adapter_dir: str | Path) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
        from safetensors.torch import load_file

        adapter_dir = Path(adapter_dir)
        state = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
        config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        scale = float(config.get("lora_alpha", 16)) / float(config.get("r", 8))
        result: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        for key, value in state.items():
            if not key.endswith(".lora_A.weight"):
                continue
            prefix = key[: -len(".lora_A.weight")]
            b_key = prefix + ".lora_B.weight"
            if b_key not in state:
                raise ValueError(f"missing {b_key}")
            module_key = prefix
            if module_key.startswith("base_model.model."):
                module_key = module_key[len("base_model.model.") :]
            result[module_key] = (value.float(), state[b_key].float(), scale)
        return result

    def add_lora_from_adapter(
        self, slot_name: str, adapter_dir: str | Path, *, trainable: bool = False
    ) -> None:
        tensors = self.load_peft_tensors(adapter_dir)
        scale = next(iter(tensors.values()))[2] if tensors else 1.0
        if any(abs(item[2] - scale) > 1e-12 for item in tensors.values()):
            raise ValueError("mixed LoRA scales in adapter")
        alpha = scale * 8
        for key, module in self.modules.items():
            if key not in tensors:
                raise KeyError(f"adapter does not contain {key}")
            a, b, _ = tensors[key]
            self._add_slot(
                key,
                slot_name,
                LoRASlot(module.in_features, module.out_features, a.shape[0], alpha, 0.0, a=a, b=b, trainable=trainable),
            )

    # ----- state checkpointing -----------------------------------------
    def clone_state(self, slot_names: Sequence[str] | None = None) -> dict[str, Any]:
        names = set(slot_names) if slot_names is not None else None
        state: dict[str, Any] = {}
        for key, module in self.modules.items():
            for name, slot in module.slots.items():
                if names is not None and name not in names:
                    continue
                if isinstance(slot, LoRASlot):
                    state[f"{key}|{name}|A"] = slot.A.detach().float().cpu().clone()
                    state[f"{key}|{name}|B"] = slot.B.detach().float().cpu().clone()
                elif isinstance(slot, MatrixBasisSlot):
                    state[f"{key}|{name}|U"] = slot.U.detach().float().cpu().clone()
                    state[f"{key}|{name}|Vh"] = slot.Vh.detach().float().cpu().clone()
                    state[f"{key}|{name}|C"] = slot.C.detach().float().cpu().clone()
                else:
                    state[f"{key}|{name}|U"] = slot.U.detach().float().cpu().clone()
                    state[f"{key}|{name}|Vh"] = slot.Vh.detach().float().cpu().clone()
                    state[f"{key}|{name}|c"] = slot.c.detach().float().cpu().clone()
        return state

    def restore_state(self, state: Mapping[str, torch.Tensor]) -> None:
        for compound, tensor in state.items():
            key, name, field = compound.split("|")
            slot = self.modules[key].slots[name]
            if field == "c":
                with torch.no_grad():
                    slot.c.copy_(tensor.to(slot.c.device))
            elif field == "C":
                with torch.no_grad():
                    slot.C.copy_(tensor.to(slot.C.device))
            else:
                target = getattr(slot, field)
                with torch.no_grad():
                    target.copy_(tensor.to(target.device))

    def save_state(self, path: str | Path, slot_names: Sequence[str] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.clone_state(slot_names), path)

    def load_state(self, path: str | Path) -> None:
        self.restore_state(torch.load(path, map_location="cpu", weights_only=True))

    # ----- generation / scoring ----------------------------------------
    def _move_inputs(self, encoded: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: value.to(self.device) for key, value in encoded.items()}

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int,
        batch_size: int = 32,
        return_token_logprobs: bool = False,
    ) -> list[dict[str, Any]]:
        if not prompts:
            return []
        old_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        self.model.eval()
        results: list[dict[str, Any]] = []
        try:
            for begin in range(0, len(prompts), batch_size):
                chunk = list(prompts[begin : begin + batch_size])
                encoded = self.tokenizer(
                    chunk,
                    add_special_tokens=False,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                )
                inputs = self._move_inputs(encoded)
                generated = self.model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    return_dict_in_generate=return_token_logprobs,
                    output_scores=return_token_logprobs,
                )
                sequences = generated.sequences if return_token_logprobs else generated
                scores = generated.scores if return_token_logprobs else None
                width = inputs["input_ids"].shape[1]
                for row_index, row in enumerate(sequences[:, width:]):
                    token_ids = row.detach().cpu().tolist()
                    end = len(token_ids)
                    if self.tokenizer.eos_token_id in token_ids:
                        end = token_ids.index(self.tokenizer.eos_token_id) + 1
                    used = token_ids[:end]
                    raw = self.tokenizer.decode(used, skip_special_tokens=True)
                    record = {
                        "raw_text": raw,
                        "generated_token_ids": used,
                        "generated_tokens": len(used),
                        "hit_max_new_tokens": len(used) >= max_new_tokens,
                    }
                    if return_token_logprobs and scores is not None:
                        logprobs = []
                        for step, token in enumerate(used):
                            if step >= len(scores):
                                break
                            logprobs.append(
                                float(torch.log_softmax(scores[step][row_index].float(), dim=-1)[int(token)].item())
                            )
                        record["token_logprobs"] = logprobs
                    results.append(record)
                del generated, inputs
                if scores is not None:
                    del scores
        finally:
            self.tokenizer.padding_side = old_side
        return results

    @torch.no_grad()
    def score_generated(
        self,
        prompts: Sequence[str],
        generated_ids: Sequence[Sequence[int]],
        *,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Return per-generated-token log-probs for each prompt/completion pair."""
        if len(prompts) != len(generated_ids):
            raise ValueError("prompt/completion length mismatch")
        outputs: list[list[float]] = []
        for begin in range(0, len(prompts), batch_size):
            chunk_prompts = prompts[begin : begin + batch_size]
            chunk_ids = generated_ids[begin : begin + batch_size]
            prompt_rows = [self.tokenizer(text, add_special_tokens=False)["input_ids"] for text in chunk_prompts]
            full_rows = [p + list(g) for p, g in zip(prompt_rows, chunk_ids)]
            width = max(len(row) for row in full_rows)
            input_rows, masks, prompt_lengths = [], [], []
            for row in full_rows:
                pad = width - len(row)
                input_rows.append(row + [self.tokenizer.pad_token_id] * pad)
                masks.append([1] * len(row) + [0] * pad)
                prompt_lengths.append(len(row) - 0)  # filled below
            for index, (prompt, gen) in enumerate(zip(prompt_rows, chunk_ids)):
                prompt_lengths[index] = len(prompt)
            inputs = {
                "input_ids": torch.tensor(input_rows, dtype=torch.long, device=self.device),
                "attention_mask": torch.tensor(masks, dtype=torch.long, device=self.device),
            }
            logits = self.model(**inputs).logits.float()
            log_probs = torch.log_softmax(logits, dim=-1)
            for index, generated in enumerate(chunk_ids):
                start = prompt_lengths[index]
                values: list[float] = []
                for offset, token in enumerate(generated):
                    position = start + offset - 1
                    values.append(float(log_probs[index, position, int(token)].item()))
                outputs.append(values)
            del logits, log_probs, inputs
        return outputs

    @torch.no_grad()
    def extract_hidden_mean(
        self,
        texts: Sequence[str],
        *,
        max_length: int = 512,
        batch_size: int = 16,
    ) -> tuple[torch.Tensor, list[int]]:
        """Frozen last-hidden masked mean; keeps the leftmost max_length tokens."""
        if not texts:
            return torch.zeros((0, 1)), []
        lengths = [len(self.tokenizer(text, add_special_tokens=True)["input_ids"]) for text in texts]
        truncated = [int(length > max_length) for length in lengths]
        outputs: list[torch.Tensor] = []
        old_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        try:
            for begin in range(0, len(texts), batch_size):
                chunk = list(texts[begin : begin + batch_size])
                encoded = self.tokenizer(
                    chunk,
                    add_special_tokens=True,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                inputs = self._move_inputs(encoded)
                hidden = self.model.model(**inputs, output_hidden_states=True).last_hidden_state
                mask = inputs["attention_mask"].bool()
                mask[:, 0] = False  # drop BOS
                weights = mask.to(hidden.dtype).unsqueeze(-1)
                denom = weights.sum(dim=1).clamp_min(1)
                outputs.append(((hidden * weights).sum(dim=1) / denom).float().cpu())
                del hidden, inputs
        finally:
            self.tokenizer.padding_side = old_side
        return torch.cat(outputs, dim=0), truncated

    def attention_output_for_calibration(
        self, input_ids: torch.Tensor, layer_indices: Sequence[int] | None = None
    ) -> dict[int, torch.Tensor]:
        """Attention outputs before the residual add for one unpadded text."""
        captured: dict[int, torch.Tensor] = {}
        handles = []
        layers = self.model.model.layers if hasattr(self.model, "model") else self.model.base_model.model.model.layers
        selected = set(layer_indices) if layer_indices is not None else None
        for index, layer in enumerate(layers):
            if selected is not None and index not in selected:
                continue

            def hook(_module, _inputs, output, idx=index):
                tensor = output[0] if isinstance(output, tuple) else output
                captured[idx] = tensor.detach()

            handles.append(layer.self_attn.register_forward_hook(hook))
        try:
            with torch.no_grad():
                self.model.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
        finally:
            for handle in handles:
                handle.remove()
        return captured


def collate_composed(
    features: Sequence[Mapping[str, Any]], pad_token_id: int
) -> tuple[dict[str, torch.Tensor], list[str]]:
    width = max(len(row["input_ids"]) for row in features)
    input_rows, mask_rows, label_rows, scenes = [], [], [], []
    for row in features:
        length = len(row["input_ids"])
        input_rows.append(list(row["input_ids"]) + [pad_token_id] * (width - length))
        mask_rows.append(list(row["attention_mask"]) + [0] * (width - length))
        label_rows.append(list(row["labels"]) + [-100] * (width - length))
        scenes.append(str(row.get("scene_id", "")))
    batch = {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
    }
    return batch, scenes
