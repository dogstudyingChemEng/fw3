"""Independent scene LoRA tagger.

Each scene owns an independently trained PEFT adapter and a scene-specific
token classification head.  The encoder weights are frozen.  A small hashing
encoder is available for offline smoke tests; production runs should use a
local HuggingFace checkpoint with ``--backend hf``.
"""

from __future__ import annotations

import json
import hashlib
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn

from .data import Entity, Example
from .schema import SceneSchema


def _seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class HashEncoder(nn.Module):
    """Deterministic tiny encoder used only when no HF checkpoint is requested."""

    def __init__(self, hidden_size: int = 96, vocab_size: int = 8192):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.config = type("Config", (), {"hidden_size": hidden_size})()
        for parameter in self.parameters():
            parameter.requires_grad = False

    @staticmethod
    def ids(texts: Sequence[str], max_length: int, vocab_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, List[List[Tuple[int, int]]]]:
        batch_ids, batch_mask, batch_offsets = [], [], []
        for text in texts:
            tokens = list(__import__("re").finditer(r"\w+|[^\w\s]", text, flags=__import__("re").UNICODE))
            ids = [1 + (int(hashlib.md5(m.group(0).lower().encode("utf-8")).hexdigest(), 16) % (vocab_size - 1)) for m in tokens][:max_length]
            offsets = [(m.start(), m.end()) for m in tokens][:max_length]
            batch_ids.append(ids)
            batch_mask.append([1] * len(ids))
            batch_offsets.append(offsets)
        width = max((len(x) for x in batch_ids), default=1)
        input_ids = torch.zeros(len(batch_ids), width, dtype=torch.long, device=device)
        mask = torch.zeros_like(input_ids)
        for i, ids in enumerate(batch_ids):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[i, : len(ids)] = 1
        return input_ids, mask, batch_offsets

    def forward(self, input_ids, attention_mask=None):
        return type("Output", (), {"last_hidden_state": self.norm(self.embedding(input_ids))})()


class SceneTagger(nn.Module):
    def __init__(self, encoder: nn.Module, num_labels: int, backend: str, lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05):
        super().__init__()
        self.backend = backend
        self.encoder = encoder
        hidden = int(encoder.config.hidden_size)
        if backend == "hf":
            from peft import LoraConfig, TaskType, get_peft_model

            # BERT-like encoders expose ``query/value`` while decoder-only
            # LLaMA-family models expose ``q_proj/v_proj``. Select modules
            # from the loaded model so a backbone swap cannot target nothing.
            module_suffixes = {name.rsplit(".", 1)[-1] for name, _ in encoder.named_modules()}
            if {"q_proj", "v_proj"}.issubset(module_suffixes):
                target_modules = ["q_proj", "v_proj"]
            elif {"query", "value"}.issubset(module_suffixes):
                target_modules = ["query", "value"]
            else:
                raise ValueError(
                    "cannot infer LoRA attention targets; expected q_proj/v_proj "
                    "or query/value in the loaded backbone"
                )

            config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
            )
            self.encoder = get_peft_model(encoder, config)
        else:
            # A LoRA update on the scene head is sufficient for the offline
            # path and keeps the same state interface as a PEFT adapter.
            self.head_base = nn.Linear(hidden, num_labels)
            self.head_a = nn.Linear(hidden, lora_r, bias=False)
            self.head_b = nn.Linear(lora_r, num_labels, bias=False)
            nn.init.zeros_(self.head_b.weight)
            for p in self.head_base.parameters():
                p.requires_grad = False
        if backend == "hf":
            # Keep the small task head in FP32 even when the decoder backbone
            # is loaded in BF16/FP16; logits then have a stable loss dtype.
            self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        # Tokenizers for BERT-like checkpoints may add token_type_ids; PEFT
        # feature encoders accept it, while the hash backend simply ignores it.
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        hidden = output.last_hidden_state
        if self.backend == "hf":
            logits = self.classifier(hidden.to(self.classifier.weight.dtype))
        else:
            logits = self.head_base(hidden) + self.head_b(self.head_a(hidden))
        return logits, hidden


@dataclass
class SceneArtifact:
    scene_id: str
    schema: SceneSchema
    model_path: str
    backend: str
    model_name: str
    max_length: int
    prototype: List[float]
    torch_dtype: Optional[str] = None


class IndependentSceneModel:
    """Train, save and load one independent scene adapter at a time."""

    def __init__(self, model_name: str = "bert-base-uncased", backend: str = "hf", device: Optional[str] = None, max_length: int = 128, lora_r: int = 8, local_files_only: bool = False, torch_dtype: Optional[str] = None):
        self.model_name = model_name
        self.backend = backend
        self.max_length = max_length
        self.lora_r = lora_r
        self.local_files_only = local_files_only
        self.torch_dtype = torch_dtype
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = None
        self.route_encoder = None
        if backend == "hf":
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
            # Some LLaMA checkpoints omit the tokenizer-level pad token.
            # Right padding keeps offsets aligned for token classification.
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "right"
            load_kwargs = {"local_files_only": local_files_only}
            if torch_dtype and torch_dtype != "auto":
                load_kwargs["dtype"] = getattr(torch, torch_dtype)
            elif torch_dtype == "auto":
                load_kwargs["dtype"] = "auto"
            self.route_encoder = AutoModel.from_pretrained(model_name, **load_kwargs).to(self.device).eval()
            for parameter in self.route_encoder.parameters():
                parameter.requires_grad = False
        else:
            self.route_encoder = HashEncoder().to(self.device).eval()
        self.artifacts: Dict[str, SceneArtifact] = {}

    def _tokenize(self, texts: Sequence[str]):
        if self.backend == "hf":
            return self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_length, return_tensors="pt", return_offsets_mapping=True)
        ids, mask, offsets = HashEncoder.ids(texts, self.max_length, self.route_encoder.embedding.num_embeddings, self.device)
        return {"input_ids": ids, "attention_mask": mask, "offset_mapping": offsets}

    @staticmethod
    def _clean_offsets(text: str, offsets: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Trim tokenizer-owned whitespace from character offsets.

        SentencePiece/BPE tokenizers used by decoder-only models can report a
        token span such as ``" Grill"`` for the entity text ``"Grill"``.
        Keeping that whitespace makes exact entity matching fail even when
        the entity boundary is otherwise correct.
        """
        cleaned = []
        for start, end in offsets:
            start, end = int(start), int(end)
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            cleaned.append((start, end))
        return cleaned

    def _clean_batch_offsets(self, texts: Sequence[str], offsets) -> List[List[Tuple[int, int]]]:
        return [
            self._clean_offsets(text, [(int(pair[0]), int(pair[1])) for pair in item_offsets])
            for text, item_offsets in zip(texts, offsets)
        ]

    def route_embedding(self, texts: Sequence[str], batch_size: int = 64) -> torch.Tensor:
        """Encode text in bounded batches so full-scene prototypes fit memory."""
        outputs = []
        for begin in range(0, len(texts), batch_size):
            batch = self._tokenize(texts[begin : begin + batch_size])
            batch.pop("offset_mapping", None)
            if self.backend == "hf":
                batch = {key: value.to(self.device) for key, value in batch.items()}
            with torch.no_grad():
                hidden = self.route_encoder(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                outputs.append(((hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)).cpu())
        return torch.cat(outputs, dim=0) if outputs else torch.empty(0, self.route_encoder.config.hidden_size)

    def _labels_from_offsets(self, example: Example, schema: SceneSchema, offsets: Sequence[Tuple[int, int]]) -> List[int]:
        labels = [-100 if end <= start else 0 for start, end in offsets]
        for entity in example.entities:
            if entity.start < 0:
                continue
            matching = [i for i, (start, end) in enumerate(offsets) if end > entity.start and start < entity.end]
            if not matching or not schema.validate_type(entity.type):
                continue
            type_index = schema.entity_types.index(entity.type)
            labels[matching[0]] = 1 + 2 * type_index
            for idx in matching[1:]:
                labels[idx] = 2 + 2 * type_index
        return labels

    def _batch(self, examples: Sequence[Example], schema: SceneSchema):
        texts = [e.text for e in examples]
        batch = self._tokenize(texts)
        offsets = batch.pop("offset_mapping")
        offsets = self._clean_batch_offsets(texts, offsets)
        if self.backend == "hf":
            batch = {key: value.to(self.device) for key, value in batch.items()}
        labels = []
        for example, item_offsets in zip(examples, offsets):
            all_offsets = [(int(pair[0]), int(pair[1])) for pair in item_offsets]
            labels.append(self._labels_from_offsets(example, schema, all_offsets))
        width = batch["input_ids"].size(1)
        target = torch.full((len(labels), width), -100, dtype=torch.long, device=self.device)
        for row, values in enumerate(labels):
            n = min(width, len(values))
            target[row, :n] = torch.tensor(values[:n], dtype=torch.long, device=self.device)
        return batch, target

    def _new_encoder(self):
        if self.backend == "hf":
            from transformers import AutoModel

            load_kwargs = {"local_files_only": self.local_files_only}
            if self.torch_dtype and self.torch_dtype != "auto":
                load_kwargs["dtype"] = getattr(torch, self.torch_dtype)
            elif self.torch_dtype == "auto":
                load_kwargs["dtype"] = "auto"
            return AutoModel.from_pretrained(self.model_name, **load_kwargs)
        return HashEncoder()

    def train_scene(self, scene_id: str, schema: SceneSchema, train_examples: Sequence[Example], output_dir: str | Path, epochs: int = 1, batch_size: int = 8, lr: float = 2e-4, seed: int = 13) -> SceneArtifact:
        if not train_examples:
            raise ValueError(f"empty training data for scene {scene_id}")
        if schema.scene_id != scene_id:
            raise ValueError("schema.scene_id and scene_id must match")
        _seed(seed)
        model = SceneTagger(self._new_encoder(), len(schema.labels), self.backend, self.lora_r).to(self.device)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        criterion = nn.CrossEntropyLoss(ignore_index=-100)
        model.train()
        for _ in range(epochs):
            order = list(range(len(train_examples)))
            random.shuffle(order)
            for start in range(0, len(order), batch_size):
                examples = [train_examples[i] for i in order[start : start + batch_size]]
                inputs, target = self._batch(examples, schema)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(**inputs)
                loss = criterion(logits.view(-1, logits.size(-1)), target.view(-1))
                loss.backward()
                optimizer.step()
        model.eval()
        prototype = self.route_embedding([e.text for e in train_examples], batch_size=max(batch_size, 64)).mean(0).detach().cpu().tolist()
        scene_dir = Path(output_dir) / scene_id
        scene_dir.mkdir(parents=True, exist_ok=True)
        trainable = {name: parameter.detach().cpu() for name, parameter in model.named_parameters() if parameter.requires_grad}
        torch.save({"state_dict": trainable, "schema": asdict(schema), "backend": self.backend, "model_name": self.model_name, "lora_r": self.lora_r}, scene_dir / "adapter.pt")
        artifact = SceneArtifact(
            scene_id,
            schema,
            str(scene_dir / "adapter.pt"),
            self.backend,
            self.model_name,
            self.max_length,
            prototype,
            self.torch_dtype,
        )
        (scene_dir / "artifact.json").write_text(json.dumps(asdict(artifact), ensure_ascii=False, indent=2), encoding="utf-8")
        self.artifacts[scene_id] = artifact
        return artifact

    def load_artifact(self, artifact_path: str | Path) -> SceneArtifact:
        payload = json.loads(Path(artifact_path).read_text(encoding="utf-8")) if str(artifact_path).endswith(".json") else None
        if payload is None:
            payload = json.loads(Path(artifact_path).with_name("artifact.json").read_text(encoding="utf-8"))
        schema = SceneSchema(**payload["schema"])
        artifact = SceneArtifact(**{**payload, "schema": schema})
        self.artifacts[artifact.scene_id] = artifact
        return artifact

    def _load_model(self, artifact: SceneArtifact) -> SceneTagger:
        payload = torch.load(artifact.model_path, map_location=self.device, weights_only=False)
        model = SceneTagger(self._new_encoder(), len(artifact.schema.labels), artifact.backend, payload.get("lora_r", self.lora_r)).to(self.device)
        model.load_state_dict(payload["state_dict"], strict=False)
        model.eval()
        return model

    def predict(self, text: str, artifact: SceneArtifact) -> Tuple[List[str], List[Tuple[int, int]]]:
        model = self._load_model(artifact)
        return self.predict_with_model(text, artifact, model)

    def predict_with_model(self, text: str, artifact: SceneArtifact, model: SceneTagger) -> Tuple[List[str], List[Tuple[int, int]]]:
        batch = self._tokenize([text])
        offsets = batch.pop("offset_mapping")[0]
        all_offsets = self._clean_offsets(text, offsets)
        valid_positions = [i for i, (a, b) in enumerate(all_offsets) if b > a]
        clean_offsets = [all_offsets[i] for i in valid_positions]
        if self.backend == "hf":
            batch = {key: value.to(self.device) for key, value in batch.items()}
        with torch.no_grad():
            logits, _ = model(**batch)
            all_tags = logits.argmax(-1)[0].detach().cpu().tolist()
            tags = [all_tags[i] for i in valid_positions]
        return [artifact.schema.labels[i] if i < len(artifact.schema.labels) else "O" for i in tags], clean_offsets

    def predict_entities(self, text: str, artifact: SceneArtifact, model: Optional[SceneTagger] = None) -> List[Dict[str, str]]:
        model = model or self._load_model(artifact)
        tags, offsets = self.predict_with_model(text, artifact, model)
        return self.decode_entities(text, tags, offsets)

    def predict_entities_batch(self, texts: Sequence[str], artifact: SceneArtifact, model: SceneTagger) -> List[List[Dict[str, str]]]:
        """Run one scene model over a batch while retaining character offsets."""
        batch = self._tokenize(texts)
        offsets = batch.pop("offset_mapping")
        offsets = self._clean_batch_offsets(texts, offsets)
        if self.backend == "hf":
            batch = {key: value.to(self.device) for key, value in batch.items()}
        with torch.no_grad():
            logits, _ = model(**batch)
            predictions = logits.argmax(-1).detach().cpu().tolist()
        results = []
        for row, item_offsets in enumerate(offsets):
            all_offsets = item_offsets
            valid_positions = [i for i, (a, b) in enumerate(all_offsets) if b > a]
            clean_offsets = [all_offsets[i] for i in valid_positions]
            tags = [artifact.schema.labels[predictions[row][i]] if predictions[row][i] < len(artifact.schema.labels) else "O" for i in valid_positions]
            results.append(self.decode_entities(texts[row], tags, clean_offsets))
        return results

    @staticmethod
    def decode_entities(text: str, tags: Sequence[str], offsets: Sequence[Tuple[int, int]]) -> List[Dict[str, str]]:
        result = []
        current = None
        for tag, (start, end) in zip(tags, offsets):
            if tag == "O" or "-" not in tag:
                if current:
                    result.append(current)
                    current = None
                continue
            prefix, typ = tag.split("-", 1)
            if prefix == "B" or current is None or current["type"] != typ:
                if current:
                    result.append(current)
                current = {"text": text[start:end], "type": typ}
            else:
                current["text"] = text[current["start"] : end]
            if current is not None:
                current["start"] = current.get("start", start)
                current["end"] = end
        if current:
            result.append(current)
        return [{"text": item["text"], "type": item["type"]} for item in result]
