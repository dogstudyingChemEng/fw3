#!/usr/bin/env python3
"""Probe peak memory for a batch-8 x 2304 chunked training step on the visible GPU."""
from __future__ import annotations
import json
import os
import torch
from scfc_lora.generative_span import SpanGenerativeLoRAExtractor
from scfc_lora.independent_lora import build_model
from scfc_select_v2.train import chunked_completion_loss

ex = SpanGenerativeLoRAExtractor(
    "/home/kanghouyu/models/Llama-3.2-1B", "cuda", "bfloat16", True,
    lora_r=8, lora_alpha=16, lora_dropout=0.05,
)
model, trainable = build_model(ex)
base = model.get_base_model()
base.config.use_cache = False
base.model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.train()
opt = torch.optim.AdamW([p for _, p in trainable], lr=2e-4)
ids = torch.randint(0, 1000, (8, 2304), device="cuda")
mask = torch.ones_like(ids)
labels = ids.clone()
labels[:, :100] = -100
results = {}
for chunk in (16, 32, 64, 96, 128, 192, 256):  # ascending: preserve successes if a larger chunk OOMs
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        loss = chunked_completion_loss(model, ids, mask, labels, chunk=chunk)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        results[chunk] = {"ok": True, "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
    except Exception as exc:
        results[chunk] = {"ok": False, "error": str(exc)[:200]}
print(json.dumps({"free_mb": round(torch.cuda.mem_get_info()[0] / 2**20, 1), "results": results}))
