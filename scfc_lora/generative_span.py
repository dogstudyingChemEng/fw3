"""Prompt-free causal-LM span extraction with completion-only targets."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import torch

from .generative import GenerativeLoRAExtractor, SampleTooLong, _token_ids, collate_features
from .span_data import SpanExample
from .span_prompt import build_span_prompt, build_span_target


def build_span_features(example: SpanExample, tokenizer: Any, max_length: int | None = None) -> dict[str, list[int]]:
    prompt_ids = _token_ids(tokenizer, build_span_prompt(example.text))
    target_ids = _token_ids(tokenizer, build_span_target(example))
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        raise ValueError("tokenizer must define eos_token_id")
    if not target_ids or target_ids[-1] != int(eos):
        target_ids.append(int(eos))
    if max_length is not None and len(prompt_ids) + len(target_ids) > max_length:
        raise SampleTooLong(f"sample exceeds max_length={max_length} without truncating target JSON")
    return {"input_ids": prompt_ids + target_ids, "attention_mask": [1] * (len(prompt_ids) + len(target_ids)), "labels": [-100] * len(prompt_ids) + target_ids, "prompt_length": len(prompt_ids), "target_length": len(target_ids)}


class SpanGenerativeLoRAExtractor(GenerativeLoRAExtractor):
    def generate_batch_texts(self, model: Any, texts: Sequence[str], max_new_tokens: int = 128) -> List[Dict[str, Any]]:
        if not texts:
            return []
        old_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            encoded = self.tokenizer([build_span_prompt(text) for text in texts], add_special_tokens=False, padding=True, truncation=False, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in encoded.items()}
            model.eval()
            with torch.no_grad():
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id)
            prompt_width = inputs["input_ids"].shape[1]
            out = []
            for row in generated[:, prompt_width:]:
                token_ids = row.detach().cpu().tolist()
                end = token_ids.index(self.tokenizer.eos_token_id) + 1 if self.tokenizer.eos_token_id in token_ids else len(token_ids)
                used = token_ids[:end]
                raw = self.tokenizer.decode(used, skip_special_tokens=True)
                out.append({"raw_text": raw, "generated_tokens": len(used), "hit_max_new_tokens": len(used) >= max_new_tokens})
            return out
        finally:
            self.tokenizer.padding_side = old_padding_side
