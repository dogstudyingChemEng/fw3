"""GPU equivalence test between the v1 single-probe signature and v2 batched probe."""

from __future__ import annotations

import tempfile

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU signature equivalence test")


def test_batched_signature_matches_v1_engine() -> None:
    from scfc_lora.function_signature import SignatureEngine
    from scfc_lora.lora_composition import ComposedLM
    from scfc_select_v2.signatures import SignatureBank

    composed = ComposedLM.from_pretrained(
        "/home/kanghouyu/models/Llama-3.2-1B", device="cuda", torch_dtype="bfloat16", local_files_only=True
    )
    module_key = "model.layers.0.self_attn.q_proj"
    torch.manual_seed(0)
    u = torch.randn(2048)
    u = u / u.norm()
    v = torch.randn(2048)
    v = v / v.norm()
    delta = torch.outer(u, v) * 0.01
    engine = SignatureEngine(composed, max_length=512)
    reference = np.asarray(engine.signature_for_delta(module_key, delta), dtype=np.float32)
    bank = SignatureBank(composed, tempfile.mkdtemp())
    candidate = bank.signature_for_delta(module_key, delta).numpy()
    cosine = float(np.dot(reference, candidate) / (np.linalg.norm(reference) * np.linalg.norm(candidate)))
    relative = float(np.linalg.norm(reference - candidate) / np.linalg.norm(reference))
    assert cosine > 0.9999
    assert relative < 0.01
